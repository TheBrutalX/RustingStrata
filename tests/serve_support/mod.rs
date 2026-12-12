//! Test-only harness for the local `rustingstrata serve` children in `tests/serve.rs` (#149).
//!
//! A TCP `connect` only proves that the listener exists; it does not prove that the serving threads can answer.
//! Every child is therefore waited on with an HTTP `GET /health` before the first application request, and every
//! child is owned by an RAII guard that kills and reaps it on panic, unwinding or an early `return`.
//! Child stderr goes to a per-test file (never `/dev/null`) and is included in readiness/request diagnostics.
#![allow(dead_code)]

use std::fs::File;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// No-model servers answer `/health` with `503` + `no model`; loaded ones answer `200`.
pub fn ready_no_model(response: &str) -> bool {
    response.contains("\r\n\r\n")
        && (response.starts_with("HTTP/1.1 200")
            || (response.starts_with("HTTP/1.1 503") && response.contains("no model")))
}

/// A model server is ready only once `/health` reports `200`.
pub fn ready_healthy(response: &str) -> bool {
    response.contains("\r\n\r\n") && response.starts_with("HTTP/1.1 200")
}

static SEQ: AtomicUsize = AtomicUsize::new(0);
static SERVER_SEQ: AtomicUsize = AtomicUsize::new(0);

/// A fresh directory per test invocation: parallel tests never share state, keys or log files.
pub fn unique_dir(label: &str) -> PathBuf {
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let ns = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let dir = std::env::temp_dir().join(format!("strata-{label}-{}-{n}-{ns}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// An owned temp directory for tests that need more than one (keys, projects, fixtures).
pub struct TempDir(PathBuf);

impl TempDir {
    pub fn new(label: &str) -> Self { TempDir(unique_dir(label)) }
    pub fn path(&self) -> &Path { &self.0 }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Pick a free loopback port. The listener is dropped before the child is spawned, so a child that cannot bind is
/// detected by `wait_ready` (it exits) and `TestServer::start` retries with a fresh port.
fn free_addr() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.local_addr().unwrap().to_string()
}

/// One probe of `/health`. A failed/partial/reset response is returned as an error; readiness polling retries it,
/// application requests never do.
fn health_probe(addr: &str) -> std::io::Result<String> {
    let mut stream = TcpStream::connect(addr)?;
    stream.set_read_timeout(Some(Duration::from_secs(2)))?;
    stream.set_write_timeout(Some(Duration::from_secs(2)))?;
    stream.write_all(format!("GET /health HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n").as_bytes())?;
    let mut response = String::new();
    let _ = stream.read_to_string(&mut response);
    Ok(response)
}

/// Last lines of the child's stderr, for diagnostics on a failed probe/request.
pub fn stderr_tail(log: &Path) -> String {
    match std::fs::read_to_string(log) {
        Ok(s) => {
            let lines: Vec<&str> = s.lines().collect();
            let from = lines.len().saturating_sub(20);
            format!("{} lines, last:\n{}", lines.len(), lines[from..].join("\n"))
        }
        Err(e) => format!("<unreadable {}: {e}>", log.display()),
    }
}

/// Whether `pid` is still alive (used by the forced-unwind regression, Unix only).
#[cfg(unix)]
pub fn process_alive(pid: u32) -> bool {
    std::fs::metadata(format!("/proc/{pid}")).is_ok()
}

/// True when something still listens on `addr`.
pub fn port_open(addr: &str) -> bool {
    TcpStream::connect(addr).is_ok()
}

/// Poll `/health` until the child answers a complete, acceptable response or `timeout` elapses.
/// `exited` lets a fake child drive the same seam in the deterministic regressions.
pub fn wait_ready<E>(
    exited: &mut E,
    addr: &str,
    ready: fn(&str) -> bool,
    timeout: Duration,
    log: &Path,
) -> Result<(), String>
where
    E: FnMut() -> Option<ExitStatus>,
{
    let start = Instant::now();
    let mut last = String::new();
    while start.elapsed() < timeout {
        if let Some(status) = exited() {
            return Err(format!(
                "server exited during startup ({status}) at {addr}; stderr: {}",
                stderr_tail(log)
            ));
        }
        last = health_probe(addr).unwrap_or_default();
        if ready(&last) {
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    Err(format!(
        "server at {addr} was not ready within {:?}; last /health response {last:?}; stderr: {}",
        timeout,
        stderr_tail(log)
    ))
}

/// A spawned server and everything needed to clean it up. `Drop` always kills, waits and checks the port,
/// including when the test panics or returns early. The temp directory belongs to the caller's `TempDir`, not
/// to the guard: two servers can use the same directory across loop iterations (#149 review F1).
pub struct TestServer {
    child: Mutex<Child>,
    addr: String,
    dir: PathBuf,
    log: PathBuf,
    label: String,
    reaped: AtomicBool,
}

impl TestServer {
    /// Spawn `make(addr)` in `dir`, capture stderr in `dir/server-<attempt>.stderr`, and wait for HTTP readiness.
    /// A child that exits before readiness (e.g. its chosen port was taken) is reaped and the spawn is retried.
    pub fn start<F>(
        label: &str,
        ready: fn(&str) -> bool,
        timeout: Duration,
        dir: &TempDir,
        make: F,
    ) -> Self
    where
        F: Fn(&str) -> Command,
    {
        let server_seq = SERVER_SEQ.fetch_add(1, Ordering::Relaxed);
        for attempt in 0..3 {
            let addr = free_addr();
            let log = dir.path().join(format!("server-{server_seq}-{attempt}.stderr"));
            let stderr = File::create(&log).unwrap();
            let mut child = make(&addr)
                .stderr(Stdio::from(stderr))
                .spawn()
                .unwrap_or_else(|e| panic!("{label}: spawn failed: {e}"));
            let mut exited = || child.try_wait().unwrap();
            match wait_ready(&mut exited, &addr, ready, timeout, &log) {
                Ok(()) => {
                    return TestServer { child: Mutex::new(child), addr, dir: dir.path().to_path_buf(), log, label: label.to_string(), reaped: AtomicBool::new(false) }
                }
                Err(e) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    if attempt == 2 {
                        panic!("{label}: {e}");
                    }
                    eprintln!("{label}: retrying startup after failed readiness: {e}");
                }
            }
        }
        unreachable!()
    }

    /// Adopt an already spawned child (used by the forced-unwind regression).
    pub fn adopt(child: Child, label: &str, addr: &str, dir: &TempDir, log: &Path) -> Self {
        TestServer {
            child: Mutex::new(child),
            addr: addr.to_string(),
            dir: dir.path().to_path_buf(),
            log: log.to_path_buf(),
            label: label.to_string(),
            reaped: AtomicBool::new(false),
        }
    }

    pub fn addr(&self) -> &str { &self.addr }
    pub fn log(&self) -> &Path { &self.log }
    pub fn dir(&self) -> &Path { &self.dir }
    pub fn pid(&self) -> u32 { self.child.lock().unwrap().id() }
    pub fn exited(&self) -> Option<ExitStatus> { self.child.lock().unwrap().try_wait().unwrap() }
    pub fn stderr(&self) -> String { stderr_tail(&self.log) }

    /// One application request with an explicit I/O timeout. No retry: after `/health` is ready, a connection
    /// error is a real failure. Long replies (MiniCPM5's 80-token answers) need more than the usual 30 s.
    pub fn try_request_for(&self, raw: &str, timeout: Duration) -> Result<String, String> {
        let mut stream = TcpStream::connect(&self.addr).map_err(|e| format!("connect: {e}"))?;
        stream.set_read_timeout(Some(timeout)).map_err(|e| format!("read timeout: {e}"))?;
        stream.set_write_timeout(Some(timeout)).map_err(|e| format!("write timeout: {e}"))?;
        stream.write_all(raw.as_bytes()).map_err(|e| format!("write: {e}"))?;
        let mut response = String::new();
        stream.read_to_string(&mut response).map_err(|e| format!("read: {e} (partial response {response:?})"))?;
        Ok(response)
    }

    pub fn try_request(&self, raw: &str) -> Result<String, String> {
        self.try_request_for(raw, Duration::from_secs(30))
    }

    /// Application request with a diagnostic that names the request, address and captured child stderr.
    pub fn request(&self, raw: &str) -> String { self.request_for(raw, Duration::from_secs(30)) }

    /// `request` with an explicit I/O timeout, keeping the same readiness and diagnostic contract.
    pub fn request_for(&self, raw: &str, timeout: Duration) -> String {
        self.try_request_for(raw, timeout).unwrap_or_else(|e| {
            let first = raw.lines().next().unwrap_or_default();
            panic!(
                "{label}: {first} at {addr} failed: {e}\nchild stderr ({log}):\n{stderr}",
                label = self.label,
                addr = self.addr,
                log = self.log.display(),
                stderr = self.stderr()
            )
        })
    }

    /// Normal-path termination: SIGTERM, wait, assert a clean exit, then mark the child reaped so `Drop` only
    /// verifies the port. On non-Unix platforms the child is killed as before (no SIGTERM contract there).
    #[cfg(unix)]
    pub fn stop(&self) {
        let pid = self.child.lock().unwrap().id().to_string();
        let status = Command::new("kill").args(["-TERM", &pid]).status().unwrap();
        assert!(status.success(), "{}: SIGTERM failed: {status}", self.label);
        let start = Instant::now();
        loop {
            if let Some(status) = self.child.lock().unwrap().try_wait().unwrap() {
                assert!(status.success(), "{}: exit after SIGTERM: {status}; stderr: {}", self.label, self.stderr());
                self.reaped.store(true, Ordering::SeqCst);
                break;
            }
            assert!(start.elapsed().as_secs() < 15, "{}: no exit after SIGTERM; stderr: {}", self.label, self.stderr());
            std::thread::sleep(Duration::from_millis(100));
        }
        assert!(!port_open(&self.addr), "{}: port {} still listening after SIGTERM", self.label, self.addr);
    }

    #[cfg(not(unix))]
    pub fn stop(&self) {
        let mut child = self.child.lock().unwrap();
        let _ = child.kill();
        let _ = child.wait();
        drop(child);
        self.reaped.store(true, Ordering::SeqCst);
    }

}

impl Drop for TestServer {
    fn drop(&mut self) {
        if !self.reaped.load(Ordering::SeqCst) {
            let mut child = self.child.lock().unwrap();
            if child.try_wait().unwrap().is_none() {
                let _ = child.kill();
            }
            let _ = child.wait();
            drop(child);
            if std::thread::panicking() {
                eprintln!("{}: test unwound; reaped child {}; stderr:\n{}", self.label, self.pid(), self.stderr());
            }
        }
        if port_open(&self.addr) {
            eprintln!("{}: port {} is still listening after the child was reaped", self.label, self.addr);
        }
        // The caller's TempDir owns this directory; only the child is ours to reap.
    }
}

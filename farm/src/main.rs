//! nr-farm: the run farm of roadmap 3y (design note `02_design/distributed_compute.md`), minimal
//! version. A coordinator (this program, on the development machine) hands independent jobs to
//! workers and brings the results back. **Push model:** the coordinator does everything over SSH
//! (keys only, inside the WireGuard network); workers hold no keys and never connect back.
//!
//! State lives in `$NR_FARM_DIR` (default `~/.nr-farm`):
//! - `workers.toml`: the machines, e.g.
//!   ```toml
//!   [[worker]]
//!   name = "gpu-box"        # any label
//!   ssh = "gpu"             # an SSH alias; omit for this machine ("local")
//!   kinds = ["cuda", "cpu"] # what it can run
//!   dir = "nr-farm"         # working folder on the worker (relative to its home)
//!   slots = 1               # jobs at a time
//!   nice = 10               # optional: priority of the job
//!   cpus = "16-31"          # optional: the job's CPU list (taskset), e.g. the cores a game does not use
//!   env = ["RAYON_NUM_THREADS=8"]  # optional
//!   ```
//! - `jobs/<name>/job.toml`, its `inputs/`, its `state.toml`, and after collection `result/`.
//!
//! A job (`job.toml` given to `nr-farm add`):
//! ```toml
//! name = "gw-ccz4-rho2"
//! commit = "HEAD"         # code version, resolved to a commit when added; "none": no code
//! requires = "cpu"        # cpu | cuda | hip
//! build = "cargo build --release -p nr-run"
//! command = "./target/release/nr-run testbed gauge-wave-0.1 --rho 2 --out $JOB/out"
//! inputs = []             # files copied into the job folder ($JOB) on the worker
//! priority = 0            # higher first (default 0); ties in the order added
//! after = ["other-job"]   # start only when these jobs are done
//! ```
//! The command runs in the code tree (or in `$JOB` without code); `$JOB` is the job folder on the
//! worker, and everything in it comes back. Builds share one `CARGO_TARGET_DIR` per worker.
//!
//! Commands: `add JOB.toml`, `status`, `dispatch`, `collect`, `run [SECONDS]` (dispatch + collect
//! in a loop until no job is queued or running), `cancel NAME` (a queued job; a running one is
//! stopped on its worker), `retry NAME` (a failed or cancelled job back into the queue).

use serde::{Deserialize, Serialize};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};

#[derive(Deserialize, Clone, Debug)]
struct Worker {
    name: String,
    ssh: Option<String>,
    kinds: Vec<String>,
    dir: String,
    #[serde(default = "one")]
    slots: usize,
    nice: Option<i32>,
    cpus: Option<String>,
    #[serde(default)]
    env: Vec<String>,
}

fn one() -> usize {
    1
}

#[derive(Deserialize)]
struct Workers {
    worker: Vec<Worker>,
}

#[derive(Deserialize, Serialize, Clone, Debug)]
struct Job {
    name: String,
    #[serde(default = "head")]
    commit: String,
    #[serde(default = "cpu")]
    requires: String,
    #[serde(default)]
    build: String,
    command: String,
    #[serde(default)]
    inputs: Vec<String>,
    #[serde(default)]
    priority: i64,
    #[serde(default)]
    after: Vec<String>,
}

fn head() -> String {
    "HEAD".into()
}
fn cpu() -> String {
    "cpu".into()
}

#[derive(Deserialize, Serialize, Clone, Debug, Default)]
struct State {
    /// queued | running | done | failed | cancelled
    status: String,
    /// order of `add`, for ties in priority
    #[serde(default)]
    seq: u64,
    worker: Option<String>,
    started: Option<String>,
    finished: Option<String>,
    exit: Option<String>,
}

fn farm_dir() -> PathBuf {
    std::env::var_os("NR_FARM_DIR").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| ".".into())).join(".nr-farm"))
}

fn now() -> String {
    let out = Command::new("date").arg("+%Y-%m-%d %H:%M:%S").output();
    out.map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string()).unwrap_or_default()
}

fn read_toml<T: for<'de> Deserialize<'de>>(p: &Path) -> Result<T, String> {
    let s = std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?;
    toml::from_str(&s).map_err(|e| format!("{}: {e}", p.display()))
}

fn write_toml<T: Serialize>(p: &Path, v: &T) -> Result<(), String> {
    std::fs::write(p, toml::to_string(v).map_err(|e| e.to_string())?).map_err(|e| format!("{}: {e}", p.display()))
}

/// Run a bash script on the worker (locally or over SSH); the script goes over stdin, so nothing
/// needs quoting. Returns stdout.
fn on(w: &Worker, script: &str, stdin_extra: Option<&[u8]>) -> Result<String, String> {
    let mut cmd = match &w.ssh {
        Some(alias) => {
            let mut c = Command::new("ssh");
            c.args(["-o", "BatchMode=yes", "-o", "ConnectTimeout=15", alias, "bash", "-s"]);
            c
        }
        None => {
            let mut c = Command::new("bash");
            c.arg("-s");
            c
        }
    };
    let mut child = cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().map_err(|e| e.to_string())?;
    {
        let mut si = child.stdin.take().unwrap();
        si.write_all(script.as_bytes()).map_err(|e| e.to_string())?;
        if let Some(b) = stdin_extra {
            si.write_all(b).map_err(|e| e.to_string())?;
        }
    }
    let out = child.wait_with_output().map_err(|e| e.to_string())?;
    if !out.status.success() {
        return Err(format!("{}: {}", w.name, String::from_utf8_lossy(&out.stderr).trim()));
    }
    Ok(String::from_utf8_lossy(&out.stdout).to_string())
}

/// Send a tar stream to the worker and unpack it in `dest` (a path relative to the worker's home).
fn send_tar(w: &Worker, tar: &[u8], dest: &str) -> Result<(), String> {
    let mut cmd = match &w.ssh {
        Some(alias) => {
            let mut c = Command::new("ssh");
            c.args(["-o", "BatchMode=yes", alias, &format!("mkdir -p {dest} && tar -x -C {dest}")]);
            c
        }
        None => {
            let mut c = Command::new("bash");
            c.args(["-c", &format!("cd ~ && mkdir -p {dest} && tar -x -C {dest}")]);
            c
        }
    };
    let mut child = cmd.stdin(Stdio::piped()).stderr(Stdio::piped()).spawn().map_err(|e| e.to_string())?;
    child.stdin.take().unwrap().write_all(tar).map_err(|e| e.to_string())?;
    let out = child.wait_with_output().map_err(|e| e.to_string())?;
    if !out.status.success() {
        return Err(format!("{}: unpacking into {dest}: {}", w.name, String::from_utf8_lossy(&out.stderr).trim()));
    }
    Ok(())
}

/// Fetch the worker's folder `src` (relative to its home) as a tar stream and unpack it in `dest`.
fn fetch_dir(w: &Worker, src: &str, dest: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dest).map_err(|e| e.to_string())?;
    let tar = match &w.ssh {
        Some(alias) => Command::new("ssh").args(["-o", "BatchMode=yes", alias, &format!("tar -c -C {src} .")]).output(),
        None => Command::new("bash").args(["-c", &format!("cd ~ && tar -c -C {src} .")]).output(),
    }
    .map_err(|e| e.to_string())?;
    if !tar.status.success() {
        return Err(format!("{}: {}", w.name, String::from_utf8_lossy(&tar.stderr).trim()));
    }
    let mut un = Command::new("tar").args(["-x", "-C"]).arg(dest).stdin(Stdio::piped()).spawn().map_err(|e| e.to_string())?;
    un.stdin.take().unwrap().write_all(&tar.stdout).map_err(|e| e.to_string())?;
    if !un.wait().map_err(|e| e.to_string())?.success() {
        return Err("unpacking the result".into());
    }
    Ok(())
}

fn jobs(dir: &Path) -> Vec<(PathBuf, Job, State)> {
    let mut v = Vec::new();
    if let Ok(rd) = std::fs::read_dir(dir.join("jobs")) {
        for e in rd.flatten() {
            let p = e.path();
            if let (Ok(j), Ok(s)) = (read_toml::<Job>(&p.join("job.toml")), read_toml::<State>(&p.join("state.toml"))) {
                v.push((p, j, s));
            }
        }
    }
    v.sort_by(|a, b| a.0.cmp(&b.0));
    v
}

fn add(dir: &Path, spec: &Path) -> Result<(), String> {
    let mut job: Job = read_toml(spec)?;
    if job.commit != "none" {
        let out = Command::new("git").args(["rev-parse", &job.commit]).output().map_err(|e| e.to_string())?;
        if !out.status.success() {
            return Err(format!("unknown commit {}", job.commit));
        }
        job.commit = String::from_utf8_lossy(&out.stdout).trim().to_string();
    }
    let jd = dir.join("jobs").join(&job.name);
    if jd.exists() {
        return Err(format!("job {} exists", job.name));
    }
    std::fs::create_dir_all(jd.join("inputs")).map_err(|e| e.to_string())?;
    let base = spec.parent().unwrap_or(Path::new("."));
    for i in &job.inputs {
        let src = base.join(i);
        let name = Path::new(i).file_name().ok_or("input without a file name")?;
        std::fs::copy(&src, jd.join("inputs").join(name)).map_err(|e| format!("{}: {e}", src.display()))?;
    }
    write_toml(&jd.join("job.toml"), &job)?;
    let seq = jobs(dir).iter().map(|(_, _, s)| s.seq).max().map_or(0, |m| m + 1);
    write_toml(&jd.join("state.toml"), &State { status: "queued".into(), seq, ..Default::default() })?;
    println!("queued {} (commit {}, requires {})", job.name, &job.commit[..job.commit.len().min(10)], job.requires);
    Ok(())
}

/// Make sure the worker has the code of `commit` (cached per commit).
fn ship_code(w: &Worker, commit: &str) -> Result<(), String> {
    let dest = format!("{}/src/{commit}", w.dir);
    let have = on(w, &format!("cd ~ && test -f {dest}/.complete && echo yes || true\n"), None)?;
    if have.trim() == "yes" {
        return Ok(());
    }
    let tar = Command::new("git").args(["archive", "--format=tar", commit]).output().map_err(|e| e.to_string())?;
    if !tar.status.success() {
        return Err(format!("git archive {commit}: {}", String::from_utf8_lossy(&tar.stderr)));
    }
    send_tar(w, &tar.stdout, &dest)?;
    on(w, &format!("cd ~ && touch {dest}/.complete\n"), None)?;
    Ok(())
}

fn start(w: &Worker, jd: &Path, job: &Job) -> Result<(), String> {
    let jdir = format!("{}/jobs/{}", w.dir, job.name);
    if job.commit != "none" {
        ship_code(w, &job.commit)?;
    }
    // inputs into the job folder
    let tar = Command::new("tar").args(["-c", "-C"]).arg(jd.join("inputs")).arg(".").output().map_err(|e| e.to_string())?;
    send_tar(w, &tar.stdout, &jdir)?;
    let prefix = match (&w.nice, &w.cpus) {
        (Some(n), Some(c)) => format!("nice -n {n} taskset -c {c} "),
        (Some(n), None) => format!("nice -n {n} "),
        (None, Some(c)) => format!("taskset -c {c} "),
        (None, None) => String::new(),
    };
    let workdir = if job.commit == "none" { "\"$JOB\"".to_string() } else { format!("\"$HOME/{}/src/{}\"", w.dir, job.commit) };
    let env: String = w.env.iter().map(|e| format!("export {e}\n")).collect();
    let build = if job.build.is_empty() || job.commit == "none" { "true".to_string() } else { job.build.clone() };
    // the job's own scripts, written on the worker: run.sh (build, then the command under the
    // worker's etiquette) and cmd.sh (the command as given), so nothing needs nested quoting
    let script = format!(
        "set -e\ncd ~\nmkdir -p {jdir}/out\ncat > {jdir}/cmd.sh <<'NR_FARM_CMD'\n{cmd}\nNR_FARM_CMD\ncat > {jdir}/run.sh <<NR_FARM_RUN\n#!/bin/bash\nexport JOB=\"\\$HOME/{jdir}\"\nexport CARGO_TARGET_DIR=\"\\$HOME/{wdir}/target\"\n{env}cd {workdir}\n( {build} ) > \"\\$JOB/build.log\" 2>&1 || {{ echo build-failed > \"\\$JOB/exit\"; exit 0; }}\n{prefix}bash \"\\$JOB/cmd.sh\" > \"\\$JOB/run.log\" 2>&1\necho \\$? > \"\\$JOB/exit\"\nNR_FARM_RUN\nrm -f {jdir}/exit\nnohup setsid bash {jdir}/run.sh > /dev/null 2>&1 < /dev/null &\necho started\n",
        cmd = job.command,
        wdir = w.dir,
        workdir = workdir.replace('$', "\\$"),
    );
    on(w, &script, None)?;
    Ok(())
}

fn dispatch(dir: &Path, workers: &[Worker]) -> Result<usize, String> {
    let all = jobs(dir);
    let mut busy: std::collections::HashMap<String, usize> = Default::default();
    for (_, _, s) in &all {
        if s.status == "running" {
            *busy.entry(s.worker.clone().unwrap_or_default()).or_default() += 1;
        }
    }
    let done: std::collections::HashSet<String> = all.iter().filter(|(_, _, s)| s.status == "done").map(|(_, j, _)| j.name.clone()).collect();
    let mut queued: Vec<_> = all.into_iter().filter(|(_, _, s)| s.status == "queued").collect();
    // highest priority first, then the order added
    queued.sort_by(|a, b| b.1.priority.cmp(&a.1.priority).then(a.2.seq.cmp(&b.2.seq)));
    let mut started = 0;
    for (jd, job, mut st) in queued {
        if !job.after.iter().all(|a| done.contains(a)) {
            continue;
        }
        let Some(w) = workers.iter().find(|w| w.kinds.contains(&job.requires) && busy.get(&w.name).copied().unwrap_or(0) < w.slots) else {
            continue;
        };
        match start(w, &jd, &job) {
            Ok(()) => {
                st.status = "running".into();
                st.worker = Some(w.name.clone());
                st.started = Some(now());
                write_toml(&jd.join("state.toml"), &st)?;
                *busy.entry(w.name.clone()).or_default() += 1;
                started += 1;
                println!("{} → {}", job.name, w.name);
            }
            Err(e) => eprintln!("{}: not started on {}: {e}", job.name, w.name),
        }
    }
    Ok(started)
}

fn collect(dir: &Path, workers: &[Worker]) -> Result<usize, String> {
    let mut n = 0;
    for (jd, job, mut st) in jobs(dir).into_iter().filter(|(_, _, s)| s.status == "running") {
        let Some(w) = workers.iter().find(|w| Some(&w.name) == st.worker.as_ref()) else { continue };
        let jdir = format!("{}/jobs/{}", w.dir, job.name);
        let exit = match on(w, &format!("cat ~/{jdir}/exit 2>/dev/null || true\n"), None) {
            Ok(s) => s.trim().to_string(),
            Err(e) => {
                eprintln!("{}: {e}", job.name);
                continue;
            }
        };
        if exit.is_empty() {
            continue;
        }
        fetch_dir(w, &jdir, &jd.join("result"))?;
        st.status = if exit == "0" { "done" } else { "failed" }.into();
        st.exit = Some(exit);
        st.finished = Some(now());
        write_toml(&jd.join("state.toml"), &st)?;
        println!("{}: {} on {} (exit {})", job.name, st.status, w.name, st.exit.as_deref().unwrap_or(""));
        n += 1;
    }
    Ok(n)
}

fn find_job(dir: &Path, name: &str) -> Result<(PathBuf, Job, State), String> {
    jobs(dir).into_iter().find(|(_, j, _)| j.name == name).ok_or_else(|| format!("no job {name}"))
}

/// Cancel a queued job, or stop a running one on its worker (the process group started by run.sh).
fn cancel(dir: &Path, workers: &[Worker], name: &str) -> Result<(), String> {
    let (jd, job, mut st) = find_job(dir, name)?;
    match st.status.as_str() {
        "queued" => {}
        "running" => {
            let w = workers.iter().find(|w| Some(&w.name) == st.worker.as_ref()).ok_or("unknown worker")?;
            let jdir = format!("{}/jobs/{}", w.dir, job.name);
            on(w, &format!("pkill -f \"bash {jdir}/run.sh\" || true; pkill -f \"bash $HOME/{jdir}/cmd.sh\" || true\n"), None)?;
        }
        other => return Err(format!("{name} is {other}")),
    }
    st.status = "cancelled".into();
    st.finished = Some(now());
    write_toml(&jd.join("state.toml"), &st)?;
    println!("{name} cancelled");
    Ok(())
}

/// Put a failed or cancelled job back into the queue.
fn retry(dir: &Path, name: &str) -> Result<(), String> {
    let (jd, _, mut st) = find_job(dir, name)?;
    if st.status != "failed" && st.status != "cancelled" {
        return Err(format!("{name} is {}", st.status));
    }
    st = State { status: "queued".into(), seq: st.seq, ..Default::default() };
    let _ = std::fs::remove_dir_all(jd.join("result"));
    write_toml(&jd.join("state.toml"), &st)?;
    println!("{name} queued again");
    Ok(())
}

fn status(dir: &Path) {
    let all = jobs(dir);
    if all.is_empty() {
        println!("no jobs in {}", dir.display());
    }
    for (_, j, s) in all {
        println!("{:<28} {:<9} {:<5} {:<12} {} {}", j.name, s.status, j.requires, s.worker.unwrap_or_default(), s.started.unwrap_or_default(), s.exit.map(|e| format!("exit {e}")).unwrap_or_default());
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dir = farm_dir();
    let workers = || -> Result<Vec<Worker>, String> { Ok(read_toml::<Workers>(&dir.join("workers.toml"))?.worker) };
    let r = match args.first().map(String::as_str) {
        Some("add") if args.len() == 2 => add(&dir, Path::new(&args[1])),
        Some("status") => {
            status(&dir);
            Ok(())
        }
        Some("dispatch") => workers().and_then(|w| dispatch(&dir, &w).map(|_| ())),
        Some("collect") => workers().and_then(|w| collect(&dir, &w).map(|_| ())),
        Some("cancel") if args.len() == 2 => workers().and_then(|w| cancel(&dir, &w, &args[1])),
        Some("retry") if args.len() == 2 => retry(&dir, &args[1]),
        Some("run") => workers().and_then(|w| {
            let every = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(60u64);
            loop {
                dispatch(&dir, &w)?;
                collect(&dir, &w)?;
                let all = jobs(&dir);
                let done: std::collections::HashSet<String> = all.iter().filter(|(_, _, s)| s.status == "done").map(|(_, j, _)| j.name.clone()).collect();
                let running = all.iter().any(|(_, _, s)| s.status == "running");
                // queued jobs that can still start (their prerequisites are done or may yet be)
                let blocked = |j: &Job| j.after.iter().any(|a| !done.contains(a) && !all.iter().any(|(_, k, s)| &k.name == a && (s.status == "queued" || s.status == "running")));
                let startable = all.iter().any(|(_, j, s)| s.status == "queued" && !blocked(j));
                if !running && !startable {
                    for (_, j, s) in &all {
                        if s.status == "queued" {
                            println!("{}: waits for a job that will not finish ({:?})", j.name, j.after);
                        }
                    }
                    return Ok(());
                }
                std::thread::sleep(std::time::Duration::from_secs(every));
            }
        }),
        _ => Err("usage: nr-farm add JOB.toml | status | dispatch | collect | run [SECONDS] | cancel NAME | retry NAME  (state in $NR_FARM_DIR, default ~/.nr-farm)".into()),
    };
    match r {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("nr-farm: {e}");
            ExitCode::FAILURE
        }
    }
}

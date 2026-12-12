//! nr-farm: a run farm for numerical-relativity studies (or any batch of independent runs built from a
//! git repository). A coordinator (this program, on the development machine) hands independent jobs to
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
//!   windows = false         # a Windows worker (PowerShell over SSH); then `affinity` instead of `cpus`:
//!   affinity = "0xFF000000" # CPU mask; with `nice` set the job runs at Idle priority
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
//! worker, and everything in it comes back. Builds share one `CARGO_TARGET_DIR` per worker. On a
//! Windows worker the build and the command are PowerShell and the folder is `$env:JOB`; jobs are
//! started through WMI so that they outlive the SSH session, and the build runs under the same
//! etiquette as the job. While a job runs the machine does not go to sleep (the job asks Windows for
//! "system required", as a video player does; nothing in the power settings changes).
//!
//! Commands: `add JOB.toml`, `status`, `dispatch`, `collect`, `run [SECONDS]` (dispatch + collect
//! in a loop until no job is queued or running), `cancel NAME` (a queued job; a running one is
//! stopped on its worker), `retry NAME` (a failed or cancelled job back into the queue), `migrate NAME`
//! (a running job to another worker, resuming from its checkpoints).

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
    #[serde(default)]
    windows: bool,
    affinity: Option<String>,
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
    /// after a migration: the worker the job left (not chosen again)
    #[serde(default)]
    avoid: Option<String>,
    /// how often the job has been moved
    #[serde(default)]
    moves: u32,
    started: Option<String>,
    finished: Option<String>,
    exit: Option<String>,
}

/// Base64 of the UTF-16LE bytes of a PowerShell script (for `powershell -EncodedCommand`).
fn ps_encode(script: &str) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let bytes: Vec<u8> = script.encode_utf16().flat_map(|u| u.to_le_bytes()).collect();
    let mut out = String::with_capacity(bytes.len() * 4 / 3 + 4);
    for ch in bytes.chunks(3) {
        let b = [ch[0], *ch.get(1).unwrap_or(&0), *ch.get(2).unwrap_or(&0)];
        let n = (b[0] as u32) << 16 | (b[1] as u32) << 8 | b[2] as u32;
        for k in 0..4 {
            if k <= ch.len() {
                out.push(T[(n >> (18 - 6 * k) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

fn win_path(p: &str) -> String {
    p.replace('/', "\\")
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
    if w.windows {
        let alias = w.ssh.as_deref().ok_or("a Windows worker needs `ssh`")?;
        let out = Command::new("ssh")
            .args(["-o", "BatchMode=yes", "-o", "ConnectTimeout=15", alias, "powershell -NoProfile -NonInteractive -ExecutionPolicy Bypass -EncodedCommand", &ps_encode(&format!("$ProgressPreference = 'SilentlyContinue'\n{script}"))])
            .output()
            .map_err(|e| e.to_string())?;
        if !out.status.success() {
            return Err(format!("{}: {}", w.name, String::from_utf8_lossy(&out.stderr).trim()));
        }
        return Ok(String::from_utf8_lossy(&out.stdout).replace('\r', ""));
    }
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
        Some(alias) if w.windows => {
            // the default SSH shell on Windows is cmd, which hands stdin to tar unchanged
            let d = win_path(dest);
            let mut c = Command::new("ssh");
            c.args(["-o", "BatchMode=yes", alias, &format!("(if not exist \"{d}\" mkdir \"{d}\") && tar -x -C \"{d}\"")]);
            c
        }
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
        Some(alias) if w.windows => Command::new("ssh").args(["-o", "BatchMode=yes", alias, &format!("tar -c -C \"{}\" .", win_path(src))]).output(),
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
            let why = String::from_utf8_lossy(&out.stderr);
            return Err(if why.contains("not a git repository") {
                format!("job {}: run nr-farm add inside the git repository whose code the job builds (or set commit = \"none\")", job.name)
            } else {
                format!("unknown commit {}", job.commit)
            });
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
    let check = if w.windows {
        format!("if (Test-Path (Join-Path $HOME '{dest}/.complete')) {{ 'yes' }}")
    } else {
        format!("cd ~ && test -f {dest}/.complete && echo yes || true\n")
    };
    if on(w, &check, None)?.trim() == "yes" {
        return Ok(());
    }
    let tar = Command::new("git").args(["archive", "--format=tar", commit]).output().map_err(|e| e.to_string())?;
    if !tar.status.success() {
        return Err(format!("git archive {commit}: {}", String::from_utf8_lossy(&tar.stderr)));
    }
    send_tar(w, &tar.stdout, &dest)?;
    // an archive carries the commit's timestamps; mark the files new so that a build cache from an
    // earlier commit cannot look newer than these sources
    let done = if w.windows {
        format!("$d = Join-Path $HOME '{dest}'; $now = Get-Date; Get-ChildItem -Recurse -File $d | ForEach-Object {{ $_.LastWriteTime = $now }}; New-Item -ItemType File -Force (Join-Path $d '.complete') | Out-Null")
    } else {
        format!("cd ~ && find {dest} -type f -exec touch {{}} + && touch {dest}/.complete\n")
    };
    on(w, &done, None)?;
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
    // a migrated job: its previous job folder (checkpoints included) goes back in place
    let moved = jd.join("moved");
    if moved.is_dir() {
        let tar = Command::new("tar").args(["-c", "-C"]).arg(&moved).arg(".").output().map_err(|e| e.to_string())?;
        send_tar(w, &tar.stdout, &jdir)?;
    }
    if w.windows {
        return start_windows(w, job, &jdir);
    }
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

/// A Windows worker: run.ps1 builds and runs the job under the worker's etiquette (Idle priority,
/// CPU mask; both are inherited by the processes it starts) and writes the exit code; it is started
/// through WMI, so it is not part of the SSH session and survives its end.
fn start_windows(w: &Worker, job: &Job, jdir: &str) -> Result<(), String> {
    let workdir = if job.commit == "none" { "$env:JOB".to_string() } else { format!("(Join-Path $HOME '{}/src/{}')", w.dir, job.commit) };
    let env: String = w
        .env
        .iter()
        .filter_map(|e| e.split_once('='))
        .map(|(k, v)| if k == "PATH_PREPEND" { format!("$env:Path = '{v}' + ';' + $env:Path\n") } else { format!("$env:{k} = '{v}'\n") })
        .collect();
    let build = if job.build.is_empty() || job.commit == "none" { "exit 0".to_string() } else { job.build.clone() };
    let idle = w.nice.is_some();
    let mask = w.affinity.clone().unwrap_or_default();
    let polite = format!(
        "function Run-Polite($file, $log) {{\n  $p = Start-Process powershell -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File',$file -PassThru -NoNewWindow -RedirectStandardOutput $log -RedirectStandardError ($log + '.err')\n  $null = $p.Handle  # without this the exit code is lost\n  {prio}\n  {aff}\n  $p.WaitForExit()\n  return $p.ExitCode\n}}\n",
        prio = if idle { "try { $p.PriorityClass = 'Idle' } catch {}" } else { "" },
        aff = if mask.is_empty() { String::new() } else { format!("try {{ $p.ProcessorAffinity = [IntPtr][int64]{mask} }} catch {{}}") },
    );
    let script = format!(
        r#"$ErrorActionPreference = 'Stop'
$j = Join-Path $HOME '{jdir}'
New-Item -ItemType Directory -Force (Join-Path $j 'out') | Out-Null
Remove-Item -Force -ErrorAction SilentlyContinue (Join-Path $j 'exit')
Set-Content -Path (Join-Path $j 'cmd.ps1') -Value @'
{cmd}
exit $LASTEXITCODE
'@
Set-Content -Path (Join-Path $j 'build.ps1') -Value @'
{build}
exit $LASTEXITCODE
'@
Set-Content -Path (Join-Path $j 'run.ps1') -Value @'
$env:JOB = Join-Path $HOME '{jdir}'
$env:CARGO_TARGET_DIR = Join-Path $HOME '{wdir}/target'
{env}Set-Location {workdir}
# keep the machine awake while the job runs (no power settings changed; released when this script ends)
Add-Type -Namespace NrFarm -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[NrFarm.Power]::SetThreadExecutionState([uint32]"0x80000001") | Out-Null
{polite}$b = Run-Polite (Join-Path $env:JOB 'build.ps1') (Join-Path $env:JOB 'build.log')
if ($b -ne 0) {{ 'build-failed' | Set-Content (Join-Path $env:JOB 'exit'); exit }}
$r = Run-Polite (Join-Path $env:JOB 'cmd.ps1') (Join-Path $env:JOB 'run.log')
"$r" | Set-Content (Join-Path $env:JOB 'exit')
'@
$cl = 'powershell -NoProfile -ExecutionPolicy Bypass -File "' + (Join-Path $j 'run.ps1') + '"'
$res = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{{ CommandLine = $cl; CurrentDirectory = $j }}
if ($res.ReturnValue -ne 0) {{ throw "WMI start failed: $($res.ReturnValue)" }}
'started'
"#,
        cmd = job.command,
        wdir = w.dir,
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
        let Some(w) = workers.iter().find(|w| w.kinds.contains(&job.requires) && busy.get(&w.name).copied().unwrap_or(0) < w.slots && Some(&w.name) != st.avoid.as_ref()) else {
            continue;
        };
        match start(w, &jd, &job) {
            Ok(()) => {
                st.status = "running".into();
                st.worker = Some(w.name.clone());
                st.started = Some(now());
                write_toml(&jd.join("state.toml"), &st)?;
                let _ = std::fs::remove_dir_all(jd.join("moved"));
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
        let probe = if w.windows {
            format!("Get-Content -ErrorAction SilentlyContinue (Join-Path $HOME '{jdir}/exit')")
        } else {
            format!("cat ~/{jdir}/exit 2>/dev/null || true\n")
        };
        let exit = match on(w, &probe, None) {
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

/// Stop a running job on its worker: the whole process group of run.sh (started with setsid), so the
/// program itself stops too, not only the scripts around it; on Windows the process tree.
fn stop_on_worker(w: &Worker, jdir: &str) -> Result<(), String> {
    if w.windows {
        let pat = win_path(jdir);
        on(w, &format!("Get-CimInstance Win32_Process | Where-Object {{ $_.CommandLine -like '*{pat}*run.ps1*' }} | ForEach-Object {{ taskkill /F /T /PID $_.ProcessId | Out-Null }}"), None)?;
    } else {
        on(w, &format!("for p in $(pgrep -f \"bash {jdir}/run.sh\"); do g=$(ps -o pgid= -p $p | tr -d ' '); [ -n \"$g\" ] && kill -TERM -- -$g; done; sleep 1; true\n"), None)?;
    }
    Ok(())
}

/// Cancel a queued job, or stop a running one on its worker.
fn cancel(dir: &Path, workers: &[Worker], name: &str) -> Result<(), String> {
    let (jd, job, mut st) = find_job(dir, name)?;
    match st.status.as_str() {
        "queued" => {}
        "running" => {
            let w = workers.iter().find(|w| Some(&w.name) == st.worker.as_ref()).ok_or("unknown worker")?;
            stop_on_worker(w, &format!("{}/jobs/{}", w.dir, job.name))?;
        }
        other => return Err(format!("{name} is {other}")),
    }
    st.status = "cancelled".into();
    st.finished = Some(now());
    write_toml(&jd.join("state.toml"), &st)?;
    println!("{name} cancelled");
    Ok(())
}

/// Move a running job to another worker (roadmap 3y-4): stop it, fetch its job folder (checkpoints
/// included) and queue it again; the next start, on a different worker, puts the folder back before the
/// command runs, so a resumable program continues from its last checkpoint.
fn migrate(dir: &Path, workers: &[Worker], name: &str) -> Result<(), String> {
    let (jd, job, mut st) = find_job(dir, name)?;
    if st.status != "running" {
        return Err(format!("{name} is {}, not running", st.status));
    }
    let w = workers.iter().find(|w| Some(&w.name) == st.worker.as_ref()).ok_or("unknown worker")?;
    let jdir = format!("{}/jobs/{}", w.dir, job.name);
    stop_on_worker(w, &jdir)?;
    let moved = jd.join("moved");
    let _ = std::fs::remove_dir_all(&moved);
    fetch_dir(w, &jdir, &moved)?;
    let _ = std::fs::remove_file(moved.join("exit"));
    st = State { status: "queued".into(), seq: st.seq, avoid: Some(w.name.clone()), moves: st.moves + 1, ..Default::default() };
    write_toml(&jd.join("state.toml"), &st)?;
    println!("{name}: stopped on {}, folder fetched, queued again (not on {})", w.name, w.name);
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
        Some("migrate") if args.len() == 2 => workers().and_then(|w| migrate(&dir, &w, &args[1])),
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
        _ => Err("usage: nr-farm add JOB.toml | status | dispatch | collect | run [SECONDS] | cancel NAME | retry NAME | migrate NAME  (state in $NR_FARM_DIR, default ~/.nr-farm)".into()),
    };
    match r {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("nr-farm: {e}");
            ExitCode::FAILURE
        }
    }
}

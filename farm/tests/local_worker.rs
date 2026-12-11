//! End to end with this machine as a local worker: inputs, environment, core list, slots, a failing
//! job, and the results coming back.
use std::process::Command;

#[test]
fn jobs_run_on_a_local_worker_and_come_back() {
    let bin = env!("CARGO_BIN_EXE_nr-farm");
    let tag = format!("nr-farm-test-{}", std::process::id());
    let farm = std::env::temp_dir().join(&tag);
    let worker_dir = format!(".{tag}-worker");
    let home = std::env::var("HOME").unwrap();
    let _ = std::fs::remove_dir_all(&farm);
    std::fs::create_dir_all(farm.join("specs")).unwrap();
    std::fs::write(farm.join("workers.toml"), format!("[[worker]]\nname = \"here\"\nkinds = [\"cpu\"]\ndir = \"{worker_dir}\"\nslots = 2\nnice = 5\nenv = [\"NR_FARM_TEST=7\"]\n")).unwrap();
    std::fs::write(farm.join("specs/in.txt"), "forty-two\n").unwrap();
    std::fs::write(farm.join("specs/a.toml"), "name = \"a\"\ncommit = \"none\"\ncommand = \"cat $JOB/in.txt > $JOB/out/a.txt; echo $NR_FARM_TEST >> $JOB/out/a.txt\"\ninputs = [\"in.txt\"]\n").unwrap();
    std::fs::write(farm.join("specs/b.toml"), "name = \"b\"\ncommit = \"none\"\ncommand = \"exit 3\"\n").unwrap();
    std::fs::write(farm.join("specs/c.toml"), "name = \"c\"\ncommit = \"none\"\ncommand = \"echo third > $JOB/out/c.txt\"\n").unwrap();
    // d waits for a; e waits for b, which fails; f is cancelled while queued, then retried
    std::fs::write(farm.join("specs/d.toml"), "name = \"d\"\ncommit = \"none\"\npriority = 5\nafter = [\"a\"]\ncommand = \"date +%s%N > $JOB/out/d.txt\"\n").unwrap();
    std::fs::write(farm.join("specs/e.toml"), "name = \"e\"\ncommit = \"none\"\nafter = [\"b\"]\ncommand = \"true\"\n").unwrap();
    std::fs::write(farm.join("specs/f.toml"), "name = \"f\"\ncommit = \"none\"\ncommand = \"echo f > $JOB/out/f.txt\"\n").unwrap();
    let run = |args: &[&str]| {
        let o = Command::new(bin).args(args).env("NR_FARM_DIR", &farm).output().unwrap();
        assert!(o.status.success(), "{args:?}: {}", String::from_utf8_lossy(&o.stderr));
        String::from_utf8_lossy(&o.stdout).to_string()
    };
    for j in ["a", "b", "c", "d", "e", "f"] {
        run(&["add", farm.join(format!("specs/{j}.toml")).to_str().unwrap()]);
    }
    run(&["cancel", "f"]);
    let out = run(&["run", "1"]);
    assert!(out.contains("e: waits for a job that will not finish"), "{out}");
    assert!(!farm.join("jobs/f/result").exists(), "a cancelled job must not run");
    run(&["retry", "f"]);
    run(&["run", "1"]);
    assert_eq!(std::fs::read_to_string(farm.join("jobs/f/result/out/f.txt")).unwrap(), "f\n");
    // d started only after a was done
    let a_done = std::fs::metadata(farm.join("jobs/a/result/out/a.txt")).unwrap().modified().unwrap();
    let d_ran = std::fs::metadata(farm.join("jobs/d/result/out/d.txt")).unwrap().modified().unwrap();
    assert!(d_ran >= a_done, "d ran before a finished");
    let status = run(&["status"]);
    println!("{status}");
    assert_eq!(std::fs::read_to_string(farm.join("jobs/a/result/out/a.txt")).unwrap(), "forty-two\n7\n");
    assert_eq!(std::fs::read_to_string(farm.join("jobs/c/result/out/c.txt")).unwrap(), "third\n");
    assert!(status.lines().any(|l| l.starts_with("b ") && l.contains("failed") && l.contains("exit 3")), "{status}");
    assert!(status.lines().any(|l| l.starts_with("e ") && l.contains("queued")), "{status}");
    let _ = std::fs::remove_dir_all(&farm);
    let _ = std::fs::remove_dir_all(format!("{home}/{worker_dir}"));
}

/// Migration (roadmap 3y-4): a resumable job (it counts to 40 and keeps its count in a file) is stopped
/// on one worker halfway, its folder fetched and the job started on the other worker, where it resumes
/// from the count; the stopped process is really gone.
#[test]
fn a_job_migrates_and_resumes() {
    let bin = env!("CARGO_BIN_EXE_nr-farm");
    let tag = format!("nr-farm-mig-{}", std::process::id());
    let farm = std::env::temp_dir().join(&tag);
    let home = std::env::var("HOME").unwrap();
    let (wa, wb) = (format!(".{tag}-a"), format!(".{tag}-b"));
    let _ = std::fs::remove_dir_all(&farm);
    std::fs::create_dir_all(farm.join("specs")).unwrap();
    std::fs::write(farm.join("workers.toml"), format!("[[worker]]\nname = \"a\"\nkinds = [\"cpu\"]\ndir = \"{wa}\"\n\n[[worker]]\nname = \"b\"\nkinds = [\"cpu\"]\ndir = \"{wb}\"\n")).unwrap();
    std::fs::write(
        farm.join("specs/count.toml"),
        "name = \"count\"\ncommit = \"none\"\ncommand = '''\nn=$(cat $JOB/count 2>/dev/null || echo 0)\necho $n >> $JOB/out/starts\nwhile [ $n -lt 40 ]; do n=$((n+1)); echo $n > $JOB/count; sleep 0.1; done\ncp $JOB/count $JOB/out/final\n'''\n",
    )
    .unwrap();
    let run = |args: &[&str]| {
        let o = Command::new(bin).args(args).env("NR_FARM_DIR", &farm).output().unwrap();
        assert!(o.status.success(), "{args:?}: {}", String::from_utf8_lossy(&o.stderr));
        String::from_utf8_lossy(&o.stdout).to_string()
    };
    run(&["add", farm.join("specs/count.toml").to_str().unwrap()]);
    assert!(run(&["dispatch"]).contains("count → a"));
    std::thread::sleep(std::time::Duration::from_millis(1500));
    run(&["migrate", "count"]);
    // the stopped job no longer counts on worker a
    let counted = std::fs::read_to_string(format!("{home}/{wa}/jobs/count/count")).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(500));
    assert_eq!(std::fs::read_to_string(format!("{home}/{wa}/jobs/count/count")).unwrap(), counted, "the stopped job still runs");
    let out = run(&["run", "1"]);
    assert!(out.contains("count → b"), "{out}");
    let starts = std::fs::read_to_string(farm.join("jobs/count/result/out/starts")).unwrap();
    let starts: Vec<u32> = starts.lines().map(|l| l.trim().parse().unwrap()).collect();
    assert_eq!(starts.len(), 2, "{starts:?}");
    assert_eq!(starts[0], 0);
    assert!(starts[1] > 0 && starts[1] < 40, "resumed from {}", starts[1]);
    assert_eq!(std::fs::read_to_string(farm.join("jobs/count/result/out/final")).unwrap().trim(), "40");
    println!("migrated after {} of 40, finished on worker b", starts[1]);
    let _ = std::fs::remove_dir_all(&farm);
    let _ = std::fs::remove_dir_all(format!("{home}/{wa}"));
    let _ = std::fs::remove_dir_all(format!("{home}/{wb}"));
}

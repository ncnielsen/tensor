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

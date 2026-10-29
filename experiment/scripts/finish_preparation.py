"""Finite dependent setup stages, no training/evaluation queue and no notifications."""
import json,pathlib,subprocess,time
R=pathlib.Path(__file__).resolve().parents[1]
python=R/".venv/bin/python"
deadline=time.monotonic()+7*24*3600
done=set()
while time.monotonic()<deadline:
    env=R/"manifests/environment.lock.txt"
    smoke=R/"manifests/smoke.json"
    environment_ready=env.exists() and smoke.exists() and json.loads(smoke.read_text()).get("all_passed",False)
    if environment_ready and "calibration" not in done:
        for dataset,arch in [("cifar10","resnet20"),("cifar10","resnet56"),("cifar100","resnet20")]:
            marker=R/"manifests"/f"calibration_{dataset}_{arch}.json"
            if not marker.exists():
                with (R/"logs"/f"calibration_{dataset}_{arch}.log").open("a") as log:
                    subprocess.run([str(python),"scripts/calibrate_cifar.py","--dataset",dataset,
                                    "--architecture",arch,"--threads","4"],cwd=R,stdout=log,stderr=log,check=True)
        done.add("calibration");print("SOURCE_CALIBRATION_COMPLETE",flush=True)
    if environment_ready and "audio_model" not in done:
        marker=R/"manifests/asset_panns_cnn14.json"
        if marker.exists() and json.loads(marker.read_text())["status"]=="ready":
            subprocess.run([str(python),"scripts/audio_smoke.py"],cwd=R,check=True)
            done.add("audio_model")
    if environment_ready and "audio_index" not in done:
        markers=[R/"manifests"/("asset_"+name+".json") for name in ("speech_commands_v2","urbansound8k")]
        if all(p.exists() and json.loads(p.read_text())["status"]=="ready" for p in markers):
            subprocess.run([str(python),"scripts/index_audio.py"],cwd=R,check=True)
            if all((R/"manifests"/(n+"_examples.jsonl")).exists() for n in ("speech_commands_v2","urbansound8k")):
                done.add("audio_index")
            else:raise RuntimeError("Audio indexing failed; inspect logs")
    if len(done)==3:
        print("DEPENDENT_PREPARATION_COMPLETE",flush=True);break
    time.sleep(30)
else:
    raise RuntimeError("Setup dependency timeout; incomplete work remains")

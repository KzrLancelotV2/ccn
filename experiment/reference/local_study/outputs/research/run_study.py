"""Sequential GPU jobs with resumable conditions and explicit completion state."""
from pathlib import Path
import argparse,datetime,json,subprocess,sys,time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]

def run():
    p=argparse.ArgumentParser();p.add_argument('--configs',nargs='+',default=['main_config.json','sensitivity_config.json','sensitivity_c100_config.json']);a=p.parse_args()
    state=ROOT/'work'/'study_state.json'
    for config in a.configs:
        state.write_text(json.dumps({'status':'running','config':config,'pid':__import__('os').getpid(),
          'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()},indent=2))
        print('START',config,flush=True)
        proc=subprocess.run([sys.executable,'-u',str(HERE/'evaluate.py'),'--config',str(HERE/config)],cwd=ROOT)
        if proc.returncode:
            state.write_text(json.dumps({'status':'failed','config':config,'returncode':proc.returncode},indent=2))
            raise SystemExit(proc.returncode)
    state.write_text(json.dumps({'status':'complete','finished_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()},indent=2))
    print('ALL REQUESTED STUDY RUNS COMPLETE',flush=True)

if __name__=='__main__':run()

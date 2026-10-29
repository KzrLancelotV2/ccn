"""Durable user-requested follow-up, with explicit failure and completion state."""
import datetime,json,os,subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]

def main():
    state_path=ROOT/'work/extra_baselines_state.json'
    def state(status,stage,**kwargs):
        state_path.write_text(json.dumps({'status':status,'stage':stage,'pid':os.getpid(),
            'updated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),**kwargs},indent=2))
    try:
        for script in ['evaluate_extra_baselines.py','analyze_extra_baselines.py']:
            state('running',script)
            print('START',script,flush=True)
            subprocess.run([sys.executable,'-u',str(HERE/script)],cwd=ROOT,check=True)
        state('complete','all three model comparisons audited')
    except Exception as error:
        state('failed','follow-up failed',error=repr(error));raise

if __name__=='__main__':main()

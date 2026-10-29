"""Resume the authorized comparison with a single GPU child at a time."""
import datetime,json,os,subprocess,sys,traceback
from pathlib import Path

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
STATE=ROOT/'work/comparison_queue_state.json'

def main():
    jobs=[('extra','run_extra_baselines.py'),
          ('original','run_study.py'),
          ('original_report','finalize_study.py'),
          ('extra_report','finalize_extra_baselines.py'),
          ('matched','evaluate_followup.py','matched_prior_config.json'),
          ('matched_analysis','analyze_followup.py','matched_prior_config.json'),
          ('native_preflight','evaluate_native_gradient.py','gradient_baselines_v2_config.json','--stop-after','12'),
          ('native_preflight_iid','replay_gradient_stream.py','--dataset','cifar10','--architecture','resnet20','--regime','iid'),
          ('native_preflight_sorted','replay_gradient_stream.py','--dataset','cifar10','--architecture','resnet20','--regime','class_sorted'),
          ('native_full','evaluate_native_gradient.py','gradient_baselines_v2_config.json'),
          ('comparison_report','finalize_comparison_stage.py')]
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    logs=ROOT/'work/comparison_queue_logs'/stamp;logs.mkdir(parents=True,exist_ok=False)
    finished=[]
    def state(status,stage,**extra):
        value={'status':status,'stage':stage,'pid':os.getpid(),
            'updated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'log_directory':str(logs),'completed_stages':finished,**extra}
        temporary=STATE.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2));temporary.replace(STATE)
    try:
        for label,script,*args in jobs:
            state('running',label);print('START',label,script,*args,flush=True)
            with (logs/f'{label}.log').open('w',encoding='utf-8') as output,(logs/f'{label}.err').open('w',encoding='utf-8') as errors:
                child=subprocess.Popen([sys.executable,'-u',str(HERE/script),*args],cwd=ROOT,stdout=output,stderr=errors)
                state('running',label,child_pid=child.pid)
                code=child.wait()
                if code:raise RuntimeError(f'{label} exited {code}; see {logs}')
            finished.append(label)
        state('complete','comparison audited; visual review and user decision remain')
    except Exception as error:
        state('failed',label,error=repr(error));traceback.print_exc();raise

if __name__=='__main__':main()

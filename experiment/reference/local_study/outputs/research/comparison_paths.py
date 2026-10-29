"""Active comparison paths; rejected runs are retained only as audit history."""
import hashlib,json,math
from pathlib import Path

HERE=Path(__file__).resolve().parent
CONFIGS={'matched_prior':'matched_prior_config.json',
         'gradient_baselines':'gradient_baselines_v2_config.json',
         'extra_baseline':'extra_baselines_config.json'}
ANALYSES={'matched_prior':'matched_prior_analysis',
          'gradient_baselines':'gradient_baselines_v2_analysis',
          'extra_baseline':'extra_baseline_analysis'}

def config_path(suite):return HERE/CONFIGS[suite]
def config(suite):return json.loads(config_path(suite).read_text())
def run_path(suite):return HERE/'results'/config(suite)['name']
def analysis_path(suite):return HERE/'results'/ANALYSES[suite]

def verified_replay(suite,dataset,architecture,regime='class_sorted'):
    """Require a complete accepted replay bound to the actual evaluated archive."""
    assert suite in ['extra_baseline','gradient_baselines']
    suffix='' if suite=='extra_baseline' else '_'+regime
    path=analysis_path(suite)/f'{dataset}_{architecture}{suffix}_official_stream_replay.json'
    replay=json.loads(path.read_text());assert replay['passed'],path
    key=f'{dataset}_{architecture}_gaussian_noise_s1_b64_{regime}_seed101'
    cfg=config(suite);folder=run_path(suite)
    metadata=json.loads((folder/f'{key}.json').read_text())
    digest=hashlib.sha256((folder/f'{key}.npz').read_bytes()).hexdigest()
    cfg_digest=hashlib.sha256(json.dumps(cfg,sort_keys=True,indent=2).encode()).hexdigest()
    assert metadata['raw_sha256']==digest and metadata['config_sha256']==cfg_digest
    if suite=='extra_baseline':
        assert replay['stream']==key and replay['images']==9000 and replay['raw_sha256']==digest
        assert list(replay['methods'])==cfg['methods']
        for row in replay['methods'].values():
            assert row['prediction_disagreements']==0
            assert math.isfinite(row['max_confidence_difference'])
    else:
        assert replay['key']==key and replay['sample_count']==9000 and replay['original_raw_sha256']==digest
        assert [row['method'] for row in replay['results']]==cfg['methods']
        for row in replay['results']:
            assert row['passed'] and row['prediction_disagreements']/9000<=.001
            assert row['disagreement_fraction']==row['prediction_disagreements']/9000
            assert row['mean_absolute_confidence_difference']<=1e-4
    return replay

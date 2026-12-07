"""Wait for the autonomous campaign, then produce independently audited results."""
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
HERE=ROOT/'runs/role_value_20261207'


def main():
    while True:
        path=HERE/'results.json'
        if path.exists() and json.loads(path.read_text()).get('complete'):break
        time.sleep(15)
    for script in ('analyze.py','recommend.py'):
        with (HERE/(script+'.log')).open('a') as log:
            subprocess.run([sys.executable,str(Path(__file__).with_name(script))],cwd=ROOT,
                           stdout=log,stderr=subprocess.STDOUT,check=True)
    temp=HERE/'finalization.json.tmp'
    temp.write_text(json.dumps({'complete':True,'recommendations':'RECOMMENDATIONS.txt',
        'analysis':'independent_analysis.json','verification':'verification.json',
        'completed_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())},indent=2)+'\n')
    temp.replace(HERE/'finalization.json')


if __name__=='__main__':main()

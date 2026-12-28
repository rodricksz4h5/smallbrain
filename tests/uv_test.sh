set -u; rm -rf /tmp/sbv; cp '/mnt/c/Users/nirma/smallbrain/.cache/uv/uv-0.14.0.data/scripts/uv' /tmp/uvbin; chmod +x /tmp/uvbin; U=/tmp/uvbin
$U venv -q /tmp/sbv --python 3.12
echo "--- old command with UV_SYSTEM_PYTHON=1"; UV_SYSTEM_PYTHON=1 VIRTUAL_ENV=/tmp/sbv $U pip install --dry-run tabulate 2>&1 | head -4
echo "--- new command"; env -u UV_SYSTEM_PYTHON -u UV_PIP_SYSTEM_PYTHON $U pip install -q --python /tmp/sbv/bin/python reasoning-gym numpy 2>&1 | tail -4
/tmp/sbv/bin/python - <<'P'
import sys,re,time
sys.path[:0]=['/mnt/c/Users/nirma/smallbrain/data_gen']
import reasoning_gym as rg
s=open('/mnt/c/Users/nirma/smallbrain/data_gen/teacher.py').read(); names=re.search(r'RG="(.+?)"',s)[1].split()
for n in names:
    t=time.time()
    try:
        d=rg.create_dataset(n,size=60,seed=77);ok=[(e['question'].strip(),str(e['answer']).strip()) for e in d];k=[x for x in ok if len(x[0])<1300 and 0<len(x[1])<=24 and '\n' not in x[1]]
        print(f"{n} usable {len(k)}/60 {time.time()-t:.1f}s |",(k[0][0][-110:].replace('\n',' / '),k[0][1]) if k else ok[0][1][:40])
    except Exception as e:print(n,'FAIL',repr(e)[:100])
P

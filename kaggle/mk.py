"""mk.py DS_DIR DS_NAME KERNEL_DIR KERNEL_NAME files... -- cells.json : small helper to build a private dataset + notebook"""
import sys,json,zipfile,os
ds,dn,kd,kn=sys.argv[1:5];i=sys.argv.index('--');fs=sys.argv[5:i];cells=json.load(open(sys.argv[i+1],encoding='utf-8'));extra=sys.argv[i+2:]
os.makedirs(ds,exist_ok=True);os.makedirs(kd,exist_ok=True)
with zipfile.ZipFile(f'{ds}/{dn}.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in fs:z.write(f'../{f}',f'{dn}/{f}')
json.dump({"title":dn,"id":f"zrodricks/{dn}","licenses":[{"name":"other"}]},open(f'{ds}/dataset-metadata.json','w'))
m=json.load(open('k01/kernel-metadata.json'));m.update(id=f"zrodricks/{kn}",title=kn,code_file=f"{kn}.ipynb",dataset_sources=["zrodricks/smallbrain-kit",f"zrodricks/{dn}"]);
m['kernel_sources']=extra;json.dump(m,open(f'{kd}/kernel-metadata.json','w'))
nb=json.load(open('k01/01_bakeoff.ipynb'));g=nb['cells'][1]
setup="import glob,os,shutil\nW='/kaggle/working/sb'\nshutil.copytree(os.path.dirname(glob.glob('/kaggle/input/**/bakeoff.py',recursive=True)[0]),W,dirs_exist_ok=True)\nfor f in %r:\n    s=[p for p in glob.glob('/kaggle/input/**/'+os.path.basename(f),recursive=True) if p.endswith(f)][0]; os.makedirs(os.path.dirname(f'{W}/{f}'),exist_ok=True); shutil.copy(s,f'{W}/{f}')\nprint(os.listdir(W))"%fs
nb['cells']=[g]+[dict(cell_type='code',metadata={},source=s,outputs=[],execution_count=None) for s in [setup]+cells]
json.dump(nb,open(f'{kd}/{kn}.ipynb','w'),indent=1)

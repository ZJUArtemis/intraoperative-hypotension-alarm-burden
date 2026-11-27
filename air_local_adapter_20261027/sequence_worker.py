"""Isolated frozen Torch inference: avoids conflicting XGBoost/libomp runtimes on macOS."""
import sys,json
from pathlib import Path
import numpy as np,torch
from models import build_sequence_model

def main():
    model_dir,input_path,output_path=sys.argv[1:]
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    bundle=json.loads((Path(model_dir)/'sequence/bundle.json').read_text());d=np.load(input_path)
    model=build_sequence_model(**bundle['arch']);model.load_state_dict(torch.load(str(Path(model_dir)/bundle['state_file']),map_location='cpu'));model.eval()
    xm=d['X_map'];xh=d['X_hr']
    mean=np.asarray(bundle['seq_mean'],dtype=np.float32);std=np.asarray(bundle['seq_std'],dtype=np.float32);p=[]
    with torch.no_grad():
        for i in range(0,len(xm),512):
            X=np.stack([xm[i:i+512],xh[i:i+512]],-1).astype(np.float32);X=((X-mean)/std).astype(np.float32)
            p.append(torch.sigmoid(model(torch.tensor(X))).numpy())
    np.save(output_path,np.concatenate(p))
if __name__=='__main__':main()

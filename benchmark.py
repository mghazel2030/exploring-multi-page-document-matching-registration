"""Synthetic form benchmark; run from project root."""
import cv2 as cv, numpy as np, pandas as pd, pytesseract, time, json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
P=Path('outputs'); W,H=640,880
NAMES=['PATIENT INTAKE','QUALITY CONTROL','SAFETY REVIEW','BATCH RELEASE','EQUIPMENT LOG']
cv.setNumThreads(2)
def save(path,a):
    """Save image.\n\n    Args:\n        path: Relative output path.\n        a: Image array.\n    """
    p=P/path; p.parent.mkdir(parents=True,exist_ok=True); assert cv.imwrite(str(p),a)
def generate():
    """Generate five templates and 50 scans.\n\n    Returns:\n        Templates and scan records with inverse geometry and printed text.\n    """
    templates=[]; scans=[]
    for k,name in enumerate(NAMES):
        for j in range(-1,10):
            rng=np.random.default_rng(1000+k*100+j+1); im=Image.new('L',(W,H),255); d=ImageDraw.Draw(im)
            try: font=ImageFont.truetype('DejaVuSans.ttf',20); bold=ImageFont.truetype('DejaVuSans-Bold.ttf',28)
            except OSError: font=ImageFont.truetype('arial.ttf',20); bold=ImageFont.truetype('arialbd.ttf',28)
            d.rectangle((24,24,616,856),outline=30,width=2); d.text((42,45),name,font=bold,fill=0); text=[name]
            labels=[['Patient ID','Date','Clinician','Ward','Status','Notes'],['Batch ID','Date','Inspector','Station','Result','Comments'],['Incident ID','Date','Reviewer','Area','Risk','Action'],['Lot ID','Date','Approver','Product','Decision','Notes'],['Asset ID','Date','Technician','Location','Condition','Service']][k]
            for i,label in enumerate(labels):
                y=115+i*(94+k*4); x=42+(i%2)*k*9; d.rectangle((x,y,598,y+70),outline=65,width=2); d.text((x+8,y+5),label,font=font,fill=0); text.append(label)
                if j>=0:
                    val=[f'R{k+1}{j+1:03d}','2026-12-08','Alex Morgan','Site '+str(k+1),'PASS','Reviewed'][i]; d.text((x+12,y+34),val,font=font,fill=20); text.append(val)
            d.text((42,805),'CONTROLLED RECORD',font=font,fill=0); text.append('CONTROLLED RECORD'); a=np.array(im)
            if j<0: templates.append(a); save(f'templates/T{k}.png',a); continue
            s=(j+1)/10; pts=np.float32([[0,0],[W-1,0],[W-1,H-1],[0,H-1]]); A=cv.getRotationMatrix2D((W/2,H/2),float(rng.uniform(-9,9)*s),1-.05*s); dst=cv.transform(pts[None],A)[0]+rng.uniform(-15,15,(4,2)).astype('float32')*s; G=cv.getPerspectiveTransform(pts,dst)
            sid=f'T{k}_S{j:02d}'; save(f'clean/{sid}.png',a)
            if j>=5: cv.ellipse(a,(530,790),(43,18),-12,0,360,100,2); cv.line(a,(470,760),(550,750),70,2)
            a=cv.warpPerspective(a,G,(W,H),borderValue=255); a=np.clip(a.astype(float)-np.linspace(0,25*s,W)[None,:]+rng.normal(0,8*s,a.shape),0,255).astype('uint8')
            if j>=3: a=cv.GaussianBlur(a,(3,3),.4+s)
            save(f'scans/{sid}.png',a); scans.append(dict(id=sid,truth=k,severity=s,image=a,H=np.linalg.inv(G),text='\n'.join(text)))
    (P/'manifest.json').write_text(json.dumps([{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in s.items() if k!='image'} for s in scans],indent=2)); return templates,scans

def detector(name):
    """Create detector and distance norm.\n\n    Args:\n        name: ORB, SIFT or SURF.\n    Returns:\n        Detector and norm.\n    """
    if name=='ORB': return cv.ORB_create(1200),cv.NORM_HAMMING
    if name=='SIFT': return cv.SIFT_create(1200),cv.NORM_L2
    return cv.xfeatures2d.SURF_create(400),cv.NORM_L2

def compare(a,b,norm):
    """Estimate candidate homography.\n\n    Args:\n        a: Scan keypoints and descriptors.\n        b: Template keypoints and descriptors.\n        norm: Descriptor distance.\n    Returns:\n        Inlier count, homography, filtered matches, mask.\n    """
    if a[1] is None or b[1] is None or len(b[1])<2: return 0,None,[],None
    good=[p[0] for p in cv.BFMatcher(norm).knnMatch(a[1],b[1],k=2) if len(p)==2 and p[0].distance<.75*p[1].distance]
    if len(good)<4: return 0,None,good,None
    M,mask=cv.findHomography(np.float32([a[0][m.queryIdx].pt for m in good]),np.float32([b[0][m.trainIdx].pt for m in good]),cv.RANSAC,3)
    if M is None or mask is None or mask.sum()<6 or not np.isfinite(M).all(): return 0,None,good,mask
    return int(mask.sum()),M,good,mask

def ocr(a):
    """Recognize printed text.\n\n    Args:\n        a: Grayscale image.\n    Returns:\n        OCR text.\n    """
    return pytesseract.image_to_string(a,config='--psm 6',timeout=30)
def cer(a,b):
    """Calculate normalized character edit distance.\n\n    Args:\n        a: Reference text.\n        b: Recognized text.\n    Returns:\n        Character error rate.\n    """
    a=' '.join(a.split()); b=' '.join(b.split()); row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        new=[i]
        for j,y in enumerate(b,1): new.append(min(new[-1]+1,row[j]+1,row[j-1]+(x!=y)))
        row=new
    return row[-1]/max(1,len(a))
def run(templates,scans):
    """Benchmark all candidates and export evidence.\n\n    Args:\n        templates: Canonical images.\n        scans: Scan records.\n    Returns:\n        Metrics dataframe.\n    """
    rows=[]; candidates=[]; status={}; (P/'ocr').mkdir(exist_ok=True); raw={}
    for s in scans:
        raw[s['id']]=ocr(s['image']); (P/'ocr'/f"{s['id']}_raw.txt").write_text(raw[s['id']],encoding='utf8')
    for name in ['ORB','SIFT','SURF']:
        try: det,norm=detector(name)
        except (cv.error,AttributeError) as e: status[name]=str(e); continue
        status[name]='available'; refs=[det.detectAndCompute(t,None) for t in templates]
        for k,t in enumerate(templates): save(f'{name}/templates/T{k}.png',cv.drawKeypoints(t,refs[k][0],None))
        for s in scans:
            a=s['image']; sid=s['id']; start=time.perf_counter(); feat=det.detectAndCompute(a,None); results=[compare(feat,b,norm) for b in refs]; scores=[r[0] for r in results]; pred=int(np.argmax(scores)) if max(scores)>0 else -1; elapsed=time.perf_counter()-start
            for k,r in enumerate(results): candidates.append(dict(method=name,scan=sid,template=k,score=r[0],ratio_matches=len(r[2])))
            save(f'{name}/{sid}/keypoints.png',cv.drawKeypoints(a,feat[0],None)); ce=np.nan; rc=np.nan; ni=0; ratio=0
            if pred>=0:
                ni,M,good,mask=results[pred]; ratio=ni/len(good); t=templates[pred]; aligned=cv.warpPerspective(a,M,(W,H),borderValue=255)
                save(f'{name}/{sid}/matches.png',cv.drawMatches(a,feat[0],t,refs[pred][0],good,None)); save(f'{name}/{sid}/inliers.png',cv.drawMatches(a,feat[0],t,refs[pred][0],good,None,matchesMask=mask.ravel().tolist())); save(f'{name}/{sid}/registered.png',aligned); save(f'{name}/{sid}/difference.png',cv.absdiff(t,aligned)); np.save(P/f'{name}/{sid}/homography.npy',M)
                txt=ocr(aligned); (P/'ocr'/f'{name}_{sid}.txt').write_text(txt,encoding='utf8'); rc=cer(s['text'],txt)
                if pred==s['truth']:
                    pts=np.float32([[[0,0],[W-1,0],[W-1,H-1],[0,H-1]]]); ce=float(np.linalg.norm(cv.perspectiveTransform(pts,M)-cv.perspectiveTransform(pts,s['H']),axis=2).mean())
            rows.append(dict(method=name,scan=sid,truth=s['truth'],prediction=pred,severity=s['severity'],keypoints=len(feat[0]),inliers=ni,inlier_ratio=ratio,corner_error_px=ce,raw_cer=cer(s['text'],raw[sid]),registered_cer=rc,matching_seconds=elapsed))
    df=pd.DataFrame(rows); df.to_csv(P/'metrics.csv',index=False); pd.DataFrame(candidates).to_csv(P/'candidates.csv',index=False); (P/'availability.json').write_text(json.dumps(status,indent=2)); return df

def report(df):
    """Summarize metrics and plot confusion and severity.\n\n    Args:\n        df: Per-scan metrics.\n    Returns:\n        Summary dataframe.\n    """
    df=df.assign(correct=df.truth==df.prediction,coverage=df.corner_error_px.notna()); summary=df.groupby('method')[['correct','coverage','corner_error_px','raw_cer','registered_cer','matching_seconds','inlier_ratio']].mean(); summary.to_csv(P/'summary.csv')
    for name,g in df.groupby('method'):
        cm=pd.crosstab(g.truth,g.prediction).reindex(index=range(5),columns=[-1,0,1,2,3,4],fill_value=0); fig,ax=plt.subplots(); ax.imshow(cm); ax.set(title=name+' confusion matrix',xlabel='Prediction (-1 = reject)',ylabel='Truth'); ax.set_xticks(range(6),cm.columns); ax.set_yticks(range(5));
        for i in range(5):
            for j in range(6): ax.text(j,i,str(cm.iloc[i,j]),ha='center',color='white' if cm.iloc[i,j]<5 else 'black')
        fig.savefig(P/f'{name}_confusion.png'); plt.close(fig)
    for key in summary.columns:
        ax=summary[key].plot.bar(title=key); ax.figure.tight_layout(); ax.figure.savefig(P/f'{key}.png'); plt.close(ax.figure)
    ax=df.groupby(['severity','method']).correct.mean().unstack().plot(marker='o',title='Accuracy by severity'); ax.figure.savefig(P/'severity.png'); plt.close(ax.figure); return summary

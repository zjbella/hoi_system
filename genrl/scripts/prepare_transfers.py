"""Prepare matched sparse and body-aligned requests for the smalltable experiment."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def rotate(p, r, origin):
    return (p-origin) @ r.T + origin


def prepare(hoi):
    bank=hoi/'outputs/generated_motion_novel_reconstruct.npz'
    motion=hoi/'data/smalltable_42clip_var5.npz'
    asset=hoi/'data/objects/smalltable'
    with np.load(bank) as b:
        names=b['motion_names']
        body=list(b['body_names'])
        fi=[body.index(n) for n in b['contact_body_names']]
        t=b['reference_window_start']+9*int(b['reference_frame_stride'])
        hand=b['contact_pos_obj'].reshape(-1,2,6,3)
        assert hashlib.sha256(motion.read_bytes()).hexdigest()==b['motion_sha256']
        assert np.array_equal(b['reference_indices'],np.arange(len(names)))
    with np.load(motion) as m:
        lengths=m['motion_lengths']
        event=lengths.cumsum()-lengths+t
        assert (t>=10).all() and (t+20<lengths).all()
        window=event[:,None]+np.arange(-10,21)
        touch=m['contact_label'][window][:,:,fi].reshape(-1,31,2,6)>0
        loc=m['object_pos_w'][window]
        rot=Rotation.from_quat(m['object_quat_w'][window].reshape(-1,4)[:,[1,2,3,0]]).as_matrix().reshape(len(names),31,3,3)
        xyz=(m['body_pos_w'][window]-loc[:,:,None])@rot
    endpoints=xyz[:,10]
    assert np.linalg.norm(endpoints[:,fi]-hand.reshape(-1,12,3),axis=-1).max()<.002
    piv=endpoints[:,body.index("pelvis")]
    shoulders=endpoints[:,[body.index(s+"_shoulder_pitch_link") for s in ("left","right")]]
    axis=shoulders[:,0]-shoulders[:,1]
    yaw=np.arctan2(-axis[:,0],axis[:,1])
    points=xyz[:,:,fi].reshape(-1,31,2,6,3)
    label=touch[:,10]
    active=label.any(2)
    center=(hand*label[...,None]).sum(2)/label.sum(2,keepdims=True).clip(min=1)
    cloud=np.load(asset/'surface.npy')
    center=cloud[cKDTree(cloud).query(center)[1]]*active[...,None]
    parts=trimesh.load(asset/'smalltable.obj',force='mesh').split(only_watertight=False)
    boxes=np.stack([part.bounds for part in parts])
    assert len(boxes)==5
    top=boxes[np.argmax(boxes[:,1,2])]
    origin=top.mean(0)
    # Snap to the nearest actual box face, including when the input is just inside.
    def snap(p):
        face=[]
        for box in boxes:
            for d in range(3):
                for side in range(2):
                    q=p.clip(*box)
                    q[...,d]=box[side,d]
                    face.append(q)
        faces=np.stack(face,-2)
        idx=np.linalg.norm(faces-p[...,None,:],axis=-1).argmin(-1)
        return np.take_along_axis(faces,idx[...,None,None],-2).squeeze(-2)
    n=len(names)
    row=np.arange(n)
    rotations=Rotation.from_euler("z",[0,90,180,270],degrees=True).as_matrix()
    poses=np.stack([rotate(piv,r,origin) for r in rotations])
    delta=np.linalg.norm(poses[:,None,:,:2]-piv[None,:,None,:2],axis=-1)
    ang=np.abs(np.angle(np.exp(1j*(yaw[None,None,:]-yaw[None,:,None]+np.arange(4)[:,None,None]*np.pi/2))))
    # Pose distance + angular difference converted to a displacement at 25 cm.
    turns=(delta+.25*ang).argmin(0)
    table=np.stack([center]+[snap(rotate(center,r,origin))*active[...,None] for r in rotations[1:]])
    aligned=table[turns,row[None]]
    handrot=np.stack([rotate(hand.reshape(n,12,3),r,origin).reshape(hand.shape) for r in rotations])
    reproj=np.linalg.norm(handrot-table[:,:,:,None],axis=-1).min(-1)
    donor_ok=((reproj<=.08)|~active).all(-1)[turns,row[None]]
    def fits(target):
        out=[]
        for j in np.array_split(row,30):
            gap=np.linalg.norm(points[j,None]-target[j,:,None,:,None],axis=-1)
            met=((gap<=.08)&touch[j,None]).any(-1)
            exact=(touch[j,None].any(-1)==active[None,:,None]).all(-1)
            ok=exact&(met|~active[None,:,None]).all(-1)
            out.append((ok[:,:,2:]&ok[:,:,1:-1]&ok[:,:,:-2]).any(-1))
        return np.concatenate(out)
    original=np.broadcast_to(center,(n,n,2,3))
    fam=np.array([s.rsplit('_v',1)[0] for s in names])
    same=(active[:,None]==active[None]).all(-1)
    dist=np.take_along_axis(delta,turns[None],axis=0)[0]
    angle=np.take_along_axis(ang,turns[None],axis=0)[0]
    valid=(fam[:,None]!=fam[None]) & donor_ok
    for target in (original,aligned):
        matches=fits(target)
        assert matches.diagonal().all()
        separation=(np.linalg.norm(target-center[:,None],axis=-1)*active[:,None]).max(-1)
        valid &= ~(matches|matches.T) & ((separation>.16)|~same)
    reach=(np.linalg.norm(shoulders[:,None]-aligned,axis=-1)*active[None]).max(-1)
    valid &= (reach<=.70) & (dist<=.25) & (angle<=np.deg2rad(45))
    print("candidates",valid.sum(1).min(),valid.sum(1).max(),"hosts with <2",row[valid.sum(1)<2])
    assert (valid.sum(1)>=2).all()
    switch=row%4==0
    preferred=valid & (turns!=0)
    preferred=np.where(preferred.any(1,keepdims=True),preferred,valid)
    kinds=preferred&(same!=switch[:,None])
    preferred=np.where(kinds.any(1,keepdims=True),kinds,preferred)
    merit=dist+.25*angle+.15*reach
    donor=np.where(preferred,merit,np.inf).argmin(1)
    held=np.isin(fam,np.unique(fam)[::5])
    dest=hoi/'outputs'
    np.savez_compressed(dest/'transfers.npz',bank_sha=hashlib.sha256(bank.read_bytes()).hexdigest(),active=active,center=center,aligned=aligned.astype('f'),turns=turns,valid=valid,donor=donor,held=held,event=t)
    report={}
    for key,ix in [('all',row),('held',row[held])]:
        j=donor[ix]
        report[key]=dict(n=len(ix),switch=int((~same[ix,j]).sum()),turns=np.bincount(turns[ix,j],minlength=4).tolist(),
            pelvis_before_cm=float(np.median(delta[0,ix,j])*100),pelvis_after_cm=float(np.median(dist[ix,j])*100),
            torso_before_deg=float(np.rad2deg(np.median(ang[0,ix,j]))),torso_after_deg=float(np.rad2deg(np.median(angle[ix,j]))),
            replay_satisfies_other=int(matches[ix,j].sum()))
    print(report)
    (dest/'alignment.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hoi',type=Path,required=True)
    prepare(parser.parse_args().hoi)

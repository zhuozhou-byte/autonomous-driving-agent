"""Refine turn reference paths to improve vehicle clearance within the lane."""
import copy
import math
import numpy as np
from types import SimpleNamespace
import local_turn_search as search


def refine_pose(result):
    """Shift and rotate the turn path slightly without changing its shape."""
    if not result['success']:
        return None
    dense=search.dense_path(result['path'])
    rear=np.array([[p['x'],p['y']] for p in dense])
    theta=np.array([p['theta'] for p in dense])
    head=np.column_stack([np.cos(theta),np.sin(theta)])
    side=np.column_stack([-head[:,1],head[:,0]])
    center=rear+search.REAR_AXLE_M*head
    corners=np.stack([center+a*search.LENGTH_M/2*head+b*search.WIDTH_M/2*side for a,b in ((-1,-1),(-1,1),(1,-1),(1,1))],axis=1)
    raw=np.asarray(result['raw_points'])
    vectors=np.diff(raw,axis=0)
    lengths=np.linalg.norm(vectors,axis=1)
    dirs=vectors/lengths[:,None]
    pivot=rear.mean(axis=0)
    width=result['corridor_width']
    def objective(params):
        dx,dy,angle=params
        scale=1.0
        rot=np.array([[math.cos(angle),-math.sin(angle)],[math.sin(angle),math.cos(angle)]])
        points=((corners-pivot)@rot.T*scale+pivot+[dx,dy]).reshape(-1,2)
        delta=points[:,None,:]-raw[:-1]
        along=np.clip(np.sum(delta*dirs,axis=-1),0,lengths)
        residual=delta-along[:,:,None]*dirs
        idx=np.argmin(np.sum(residual**2,axis=-1),axis=1)
        chosen=residual[np.arange(len(points)),idx]
        lat=dirs[idx,0]*chosen[:,1]-dirs[idx,1]*chosen[:,0]
        return float(np.max(np.abs(lat))-width/2)
    rng=np.random.default_rng(0)
    lower=np.array([-.15,-.15,-math.radians(1)])
    upper=np.array([.15,.15,math.radians(1)])
    population=rng.uniform(lower,upper,(32,3))
    population[0]=0
    scores=np.array([objective(x) for x in population])
    for iteration in range(90):
        for i in range(len(population)):
            a,b,c=rng.choice(np.delete(np.arange(32),i),3,replace=False)
            trial=np.clip(population[a]+.7*(population[b]-population[c]),lower,upper)
            mask=rng.random(3)<.8
            mask[rng.integers(3)]=True
            trial=np.where(mask,trial,population[i])
            score=objective(trial)
            if score<scores[i]: population[i],scores[i]=trial,score
    best=int(np.argmin(scores))
    opt=SimpleNamespace(x=population[best],fun=scores[best])
    refined=copy.deepcopy(result)
    dx,dy,angle=opt.x
    scale=1.0
    rot=np.array([[math.cos(angle),-math.sin(angle)],[math.sin(angle),math.cos(angle)]])
    for pose in refined['path']:
        xy=(np.array([pose['x'],pose['y']])-pivot)@rot.T*scale+pivot+[dx,dy]
        pose.update(x=float(xy[0]),y=float(xy[1]),theta=pose['theta']+float(angle),steer=math.atan(math.tan(pose['steer']*search.MAX_STEER)/scale)/search.MAX_STEER,ds=float(search.DS*scale))
    refined['refinement']=dict(translation=[float(dx),float(dy)],rotation_rad=float(angle),scale=float(scale),sampled_excess_m=float(opt.fun),method='rigid_bicycle_placement')
    return refined

def refine_controls(result):
    """Adjust reference steering values to improve lane clearance within vehicle limits."""
    if not result['success']: return None
    poses=result['path']; count=len(poses)-1
    base=np.array([math.tan(p['steer']*search.MAX_STEER)/search.WHEELBASE for p in poses[1:]])
    limit=math.tan(search.MAX_STEER)/search.WHEELBASE
    raw=np.asarray(result['raw_points']); vectors=np.diff(raw,axis=0)
    lengths=np.linalg.norm(vectors,axis=1); dirs=vectors/lengths[:,None]
    width=result['corridor_width']
    start=np.array([poses[0]['x'],poses[0]['y']]); angle=poses[0]['theta']
    goal=raw[-1]-(2+search.REAR_AXLE_M)*dirs[-1]
    goal_angle=math.atan2(dirs[-1,1],dirs[-1,0])
    def trajectory(params):
        correction=np.interp(np.arange(count),np.linspace(0,count-1,8),params[3:])
        curvature=np.clip(base+correction,-limit,limit)
        k=np.repeat(curvature,4); step=search.DS/4
        headings=np.r_[angle+params[2],angle+params[2]+np.cumsum(k*step)]
        mid=(headings[:-1]+headings[1:])/2
        distance=step*np.sinc(k*step/(2*np.pi))
        rear=np.vstack([start+params[:2],start+params[:2]+np.cumsum(np.column_stack([np.cos(mid),np.sin(mid)])*distance[:,None],axis=0)])
        return rear,headings,curvature
    def objective(params):
        rear,headings,_=trajectory(params)
        head=np.column_stack([np.cos(headings),np.sin(headings)])
        side=np.column_stack([-head[:,1],head[:,0]])
        center=rear+search.REAR_AXLE_M*head
        corners=np.stack([center+a*search.LENGTH_M/2*head+b*search.WIDTH_M/2*side for a,b in ((-1,-1),(-1,1),(1,-1),(1,1))],axis=1).reshape(-1,2)
        delta=corners[:,None,:]-raw[:-1]
        along=np.clip(np.sum(delta*dirs,axis=-1),0,lengths)
        residual=delta-along[:,:,None]*dirs
        idx=np.argmin(np.sum(residual**2,axis=-1),axis=1)
        chosen=residual[np.arange(len(corners)),idx]
        lat=dirs[idx,0]*chosen[:,1]-dirs[idx,1]*chosen[:,0]
        excess=float(np.max(np.abs(lat))-width/2)
        end_angle=abs((headings[-1]-goal_angle+np.pi)%(2*np.pi)-np.pi)
        return excess+10*max(0,np.linalg.norm(rear[-1]-goal)-.64)+10*max(0,end_angle-math.radians(7.9))
    rng=np.random.default_rng(0)
    limits=np.r_[.08,.08,math.radians(.5),np.full(8,.008)]
    population=rng.uniform(-limits,limits,(44,11)); population[0]=0
    scores=np.array([objective(x) for x in population])
    for iteration in range(160):
        best=int(np.argmin(scores))
        if scores[best] < .028: break
        for i in range(len(population)):
            a,b=rng.choice(np.delete(np.arange(44),i),2,replace=False)
            trial=np.clip(population[i]+.7*(population[best]-population[i])+.7*(population[a]-population[b]),-limits,limits)
            mask=rng.random(11)<.85; mask[rng.integers(11)]=True
            trial=np.where(mask,trial,population[i]); score=objective(trial)
            if score<scores[i]: population[i],scores[i]=trial,score
    best=int(np.argmin(scores)); rear,headings,curvature=trajectory(population[best])
    refined=copy.deepcopy(result); refined['path']=[]
    for i in range(count+1):
        idx=i*4
        refined['path'].append(dict(x=float(rear[idx,0]),y=float(rear[idx,1]),theta=float(headings[idx]),steer=float(math.atan(curvature[max(0,i-1)]*search.WHEELBASE)/search.MAX_STEER)))
    refined['refinement']=dict(method='bounded_continuous_steering',objective=float(scores[best]),iterations=iteration+1)
    return refined


def check_placement(result):
    """Check path endpoint positions, headings and steering against existing limits."""
    raw=np.asarray(result['raw_points'])
    vectors=np.diff(raw,axis=0); directions=vectors/np.linalg.norm(vectors,axis=1)[:,None]
    for index,direction,target in ((0,directions[0],raw[0]+(2-search.REAR_AXLE_M)*directions[0]),
            (-1,directions[-1],raw[-1]-(2+search.REAR_AXLE_M)*directions[-1])):
        pose=result['path'][index]
        angle=abs((pose['theta']-math.atan2(direction[1],direction[0])+np.pi)%(2*np.pi)-np.pi)
        if np.linalg.norm(np.array([pose['x'],pose['y']])-target)>=.65 or angle>=math.radians(8):
            raise ValueError('refined_endpoint_outside_native_join_bounds')
    if any(abs(p['steer'])>1+1e-9 for p in result['path']):
        raise ValueError('refined_steering_exceeds_vehicle_limit')

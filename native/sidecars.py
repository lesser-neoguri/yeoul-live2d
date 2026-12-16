"""Cubism manifest, expression files, motions, and spring settings."""
import json
import math


# Parameter, delay, mobility, radius, angle scale. Use separate pendulums
# for the left and right tips, with shorter segments for the lighter tufts.
HAIR = {
    'nape':     ('HairBack',    .76,.65,11.2,2.18),
    'sideL':    ('HairSideL',   .82,.69, 9.7,2.08),
    'sideR':    ('HairSideR',   .80,.68,10.3,2.10),
    'lockL':    ('HairLockL',   .77,.72, 8.8,1.96),
    'lockR':    ('HairLockR',   .79,.73, 8.4,1.94),
    'fringeL':  ('HairFrontL',  .86,.66, 6.6,1.86),
    'fringeC':  ('HairFront',   .84,.64, 7.1,1.88),
    'fringeR':  ('HairFrontR',  .83,.61, 7.8,1.82),
    'forelock': ('HairForelock',.89,.69, 5.7,1.76),
    'curl':     ('HairCurl',    .94,.71, 4.8,1.68),
}

# Each long piece has a second, distinct bend along the same pendulum.
MID_HAIR = {
    'sideL':'HairSideMidL', 'sideR':'HairSideMidR',
    'lockL':'HairLockMidL', 'lockR':'HairLockMidR',
}


def physics():
    settings, labels = [], []
    chains = dict(HAIR,ears=('EarSwing', .68, .58, 5.0, 1.7))
    for i,(piece,(dest,delay,mobility,radius,scale)) in enumerate(chains.items()):
        name = 'PhysicsSetting'+str(i+1)
        labels.append({'Id':name, 'Name':dest})
        axis = [('AngleX','X',55), ('AngleY','Y',10), ('AngleZ','Angle',35)]
        inp = [dict(Source=dict(Target='Parameter',Id='Param'+param), Type=t,
                    Weight=w, Reflect=True) for param,t,w in axis]
        out = []
        vertices = [dict(Position=dict(X=0,Y=0),Mobility=1,Delay=1,Acceleration=1,Radius=0)]
        def link(channel,length,lag,freedom,gain):
            y=vertices[-1]['Position']['Y']+length
            out.append(dict(Destination=dict(Target='Parameter',Id='Param'+channel),
                            VertexIndex=len(vertices), Scale=gain, Weight=100,
                            Type='Angle', Reflect=False))
            vertices.append(dict(Position=dict(X=0,Y=y),Mobility=freedom,Delay=lag,
                                 Acceleration=1.34,Radius=length))
        if piece in MID_HAIR:
            link(MID_HAIR[piece],radius*.56,delay*.88,mobility*.90,scale*.85)
            link(dest,radius*.44,delay,mobility,scale)
        else:
            link(dest,radius,delay,mobility,scale)
        norm = dict(Position=dict(Minimum=-6, Maximum=6, Default=0),
                    Angle=dict(Minimum=-20, Maximum=20, Default=0))
        settings.append(dict(Id=name,Input=inp,Output=out,Vertices=vertices,Normalization=norm))
    n = len(settings)
    meta = dict(PhysicsSettingCount=n,TotalInputCount=n*3,
                TotalOutputCount=sum(len(g['Output']) for g in settings),
                VertexCount=sum(len(g['Vertices']) for g in settings),Fps=60,PhysicsDictionary=labels,
                EffectiveForces=dict(Gravity=dict(X=0,Y=-1),Wind=dict(X=0,Y=0)))
    return dict(Version=3,Meta=meta,PhysicsSettings=settings)


EXPS = {
    'Joy': dict(MouthForm=1,EyeLOpen=0,EyeROpen=0,BrowLY=.48,BrowRY=.48,Cheek=.6),
    'Wink': dict(EyeLOpen=0, MouthForm=.85, Cheek=.72,BrowLY=.55,EarTwitch=.52),
    'Shy': dict(MouthForm=-.32,EyeBallX=-.68,EyeBallY=-.45,Cheek=1,
                BrowLAngle=.8,BrowRAngle=.8,EarTwitch=.88),
    'Surprise': dict(EyeLOpen=1.2,EyeROpen=1.2,MouthOpenY=.72,MouthForm=-1,
                     BrowLY=.87,BrowRY=.87,EarTwitch=-.8),
}


def idle():
    # Only untracked parameters are animated by this optional loop.
    duration = 8
    breath = [(i/8, round(.5-.5*math.cos(i*math.pi/16),5)) for i in range(65)]
    twitch = [(0,0),(2.6,0),(2.75,-.55),(2.89,.42),(3.03,-.15),(3.24,0),
              (6.7,0),(6.85,-.43),(7.04,.3),(7.38,0),(duration,0)]
    curves = []
    for name,pts in [('Breath',breath),('EarTwitch',twitch)]:
        seg = list(pts[0])
        for t,v in pts[1:]:
            seg.extend([0,t,v])
        curves.append(dict(Target='Parameter',Id='Param'+name,Segments=seg))
    n = len(breath)+len(twitch)
    meta = dict(Duration=duration,Fps=30,Loop=True,AreBeziersRestricted=True,
                CurveCount=2,TotalSegmentCount=n-2,TotalPointCount=n,
                UserDataCount=0,TotalUserDataSize=0)
    return dict(Version=3,Meta=meta,Curves=curves,UserData=[])


def turn():
    # The eyes lead, then the neck, then the shoulders. Only this explicit
    # one-shot animation drives tracking channels. Idle never overrides them.
    blink = [(0,1),(2.32,1),(2.4,0),(2.44,0),(2.57,1),
             (5.29,1),(5.37,0),(5.41,0),(5.54,1),(6,1)]
    keys = dict(
        AngleX=[(0,0),(.30,0),(1.32,-30),(1.72,-30),(2.78,0),(3.10,0),
                (4.12,30),(4.52,30),(5.66,0),(6,0)],
        AngleY=[(0,0),(.35,0),(1.44,5),(2.40,-4),(2.91,0),(3.23,0),
                (4.28,-5),(5.37,3),(5.74,0),(6,0)],
        AngleZ=[(0,0),(.40,0),(1.69,-2.6),(2.82,0),(3.22,0),
                (4.48,2.6),(5.72,0),(6,0)],
        BodyAngleX=[(0,0),(.50,0),(1.65,-3.2),(2.92,0),(3.33,0),
                    (4.46,3.2),(5.76,0),(6,0)],
        EyeBallX=[(0,0),(.18,0),(.48,-.48),(1.36,-.12),(1.76,-.12),(2.19,.27),
                  (2.70,0),(2.97,0),(3.27,.48),(4.21,.12),(4.51,.12),(5.04,-.27),
                  (5.60,0),(6,0)],
        EyeLOpen=blink,EyeROpen=blink)
    curves = []
    count = 0
    for name,pts in keys.items():
        seg = list(pts[0])
        for (ta,va),(tb,vb) in zip(pts,pts[1:]):
            # Restricted cubic Bezier, control times at 1/3 and 2/3.
            seg.extend([1,round((2*ta+tb)/3,7),va,round((ta+2*tb)/3,7),vb,tb,vb])
            count += 1
        curves.append(dict(Target='Parameter',Id='Param'+name,Segments=seg))
    meta = dict(Duration=6,Fps=60,Loop=False,AreBeziersRestricted=True,
                CurveCount=len(curves),TotalSegmentCount=count,TotalPointCount=len(curves)+3*count,
                UserDataCount=0,TotalUserDataSize=0)
    return dict(Version=3,Meta=meta,Curves=curves,UserData=[])


def save_sidecars(out,params,layers,size):
    def write(filename,obj):
        path = out / filename
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('w',encoding='utf-8',newline='\n') as f:
            f.write(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
    def group(k):
        if k.startswith(('Hair','Ear')):
            return 'EarsHair'
        if k.startswith(('Angle','Body','Breath')):
            return 'Pose'
        return 'Face'
    display = dict(Version=3,
        Parameters=[dict(Id='Param'+k,GroupId=group(k),Name=k) for k in params],
        ParameterGroups=[dict(Id=i,Name=n,GroupId='') for i,n in [
            ('Pose','자세'),('Face','표정'),('EarsHair','귀와 머리카락')]],
        Parts=[dict(Id='Part_'+k,Name=k) for k in layers])
    write('Yeoul.cdi3.json',display)
    write('Yeoul.physics3.json',physics())
    write('motions/Idle.motion3.json',idle())
    write('motions/Turn.motion3.json',turn())
    expr = []
    for name,values in EXPS.items():
        path = 'expressions/'+name+'.exp3.json'
        expr.append(dict(Name=name,File=path))
        write(path,dict(Type='Live2D Expression',FadeInTime=.18,FadeOutTime=.28,
              Parameters=[dict(Id='Param'+k,Value=v,Blend='Overwrite')
                          for k,v in values.items()]))
    refs = dict(Moc='Yeoul.moc3',Textures=[f'Yeoul.{size}/texture_00.png'],
                Physics='Yeoul.physics3.json',DisplayInfo='Yeoul.cdi3.json',
                Expressions=expr,Motions=dict(Idle=[dict(File='motions/Idle.motion3.json')],
                Turn=[dict(File='motions/Turn.motion3.json',FadeInTime=.15,FadeOutTime=.16)]))
    groups = [dict(Target='Parameter',Name='EyeBlink',Ids=['ParamEyeLOpen','ParamEyeROpen']),
              dict(Target='Parameter',Name='LipSync',Ids=['ParamMouthOpenY'])]
    write('Yeoul.model3.json',dict(Version=3,FileReferences=refs,Groups=groups,HitAreas=[]))

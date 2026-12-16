"""Facial performances available to every native portrait, independent of its props."""

# A preset drives only its own facial channels. In particular it cannot turn
# the head, turn off accessories or take over the idle/body motion.
FACES = {
    "Joy":"기쁨", "Wink":"윙크", "Shy":"수줍음", "Surprise":"놀람",
    "Blush":"홍조", "Cry":"눈물", "Dim":"빛 잃은 눈", "Sparkle":"별빛 눈", "Smile":"미소",
}


def face(eyes, brows, angles, mouth, **detail):
    def pair(v):
        return v if isinstance(v,tuple) else (v,v)
    left,right = pair(eyes)
    ly,ry = pair(brows)
    la,ra = pair(angles)
    return dict(EyeLOpen=left, EyeROpen=right, BrowLY=ly, BrowRY=ry,
                BrowLAngle=la, BrowRAngle=ra, MouthOpenY=mouth[0], MouthForm=mouth[1], **detail)


# The eye suffix is anatomical. Negative brow angles pull the inner ends down.
# Keep these IDs stable so that adding a new suit does not renumber face keys.
EXTRA = {
    "Angry": ("화남",face(.68,-.92,-1,(0,-1),Cheek=.64,Pupil=-.52,EyeLight=.25)),
    "Worried": ("걱정",face(.91,.32,1,(.26,-.78),EyeBallY=-.75,EyeBallX=-.38,Pupil=.35)),
    "Drowsy": ("졸림",face(.32,-.26,.32,(.34,-1),EyeLight=.28,EyeBallY=-.42,MouthPout=.67)),
    "Laugh": ("활짝 웃기",face(0,.76,.28,(.94,1),EyeSmile=1,Cheek=.86)),
    "Pout": ("삐침",face(.81,-.44,-.72,(0,-.95),EyeBallX=.93,Cheek=1,MouthPout=1)),
    "Skeptical": ("의심",face((.43,.95),(-.85,.96),(-.88,.46),(0,-.59),
                              EyeBallX=-.84,EyeLight=.54,MouthSkew=-.8)),
    "Playful": ("장난",face((1.13,0),(.55,-.26),(.2,-.47),(.54,.94),EyeSmile=.8,
                         MouthSkew=.7,Cheek=.64,EyeBallX=.47)),
    "Amazed": ("감탄",face(1.19,.97,.32,(.59,.73),StarEye=1,Pupil=1,Cheek=.63,EyeBallY=.49)),
    "Sobbing": ("울먹임",face(.39,.61,1,(.78,-.89),Tear=1,Cheek=.94,EyeLight=.65)),
    "Smirk": ("씨익",face((.79,.6),(.92,-.44),(.68,-.5),(0,.87),
                        MouthSkew=1,EyeBallX=.58,EyeBallY=.15,Cheek=.25)),
}


# Preserve the first ten Alt+digit chords. The garment presets already
# occupy Shift+F1 through F3. These expressions use Shift+F4 through F8.
REACTIONS = {
    "Focus": ("집중",face(.72,-.44,-.23,(.08,-.25),EyeBallY=-.49,Pupil=-.4,EyeLight=.72)),
    "Relief": ("안도",face(.21,.23,.76,(0,.78),EyeSmile=.88,Cheek=.41,EyeBallY=-.58)),
    "Gasp": ("화들짝",face(1.19,.89,.84,(.76,-.7),Pupil=-.9,EyeBallY=.3,MouthPout=.81)),
    "Curious": ("궁금",face((1.15,.85),(.87,-.08),(.47,-.38),(.30,.21),
                          MouthSkew=.61,EyeBallX=-.63,EyeBallY=.66,Pupil=.6)),
    "Yawn": ("하품",face(0,.52,.43,(1.,-.9),MouthPout=.73,MouthSkew=-.34,Cheek=.47)),
}
FITTED = {**EXTRA,**REACTIONS}


def candidates(values, limits):
    """Sample strengths in each channel's native range around its neutral value."""
    for strength in (.82,1.,1.18):
        pose = {}
        for name,value in values.items():
            key = "Param"+name
            lo,base,hi = limits[key]
            # Closed lids and the line/open mouth handoff must stay exact.
            pinned = value==0 and (name.endswith("Open") or name=="MouthOpenY")
            v = value if pinned else base+(value-base)*strength
            if name in ("EyeLOpen","EyeROpen") and value>0:
                v = max(.25,v)
            pose[key] = round(min(hi,max(lo,v)),5)
        yield strength,pose

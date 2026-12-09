"""Curated training priorities, not a statistical ranking of vehicle registrations.
Match catalogue make/model slugs, never assign a new identity or change a split.
"""
import re
COMMON={
    'renault': 'clio megane scenic grandscenic captur twingo kadjar austral arkana zoe kangoo laguna espace trafic master',
    'peugeot': '106 107 108 205 206 206plus 207 208 2008 306 307 308 3008 406 407 408 508 5008 partner rifter expert boxer',
    'citroen': 'c1 c2 c3 c3aircross c4 c4cactus c4picasso grandc4picasso c4spacetourer c5 c5aircross ds3 ds4 ds5 berlingo xsara xsarapicasso saxo jumper jumpy',
    'ds': '3 3crossback ds3 ds3crossback 4 ds4 7 7crossback ds7 ds7crossback',
    'dsautomobiles': '3 3crossback ds3 ds3crossback 4 ds4 7 7crossback ds7 ds7crossback',
    'dacia': 'sandero logan duster jogger spring',
    'volkswagen': 'golf polo passat tiguan touran t roc troc tcross up caddy transporter id3 id4',
    'vw': 'golf polo passat tiguan touran troc tcross up caddy transporter id3 id4',
    'bmw': '1 2 3 4 5 7 1series 2series 3series 4series 5series 7series series1 series2 series3 series4 series5 serie1 serie2 serie3 serie4 serie5 x1 x2 x3 x4 x5 m2 m3 m4 i3 i4',
    'audi': 'a1 a2 a3 a4 a5 a6 q2 q3 q5 tt',
    'mercedesbenz': 'aclass bclass cclass eclass classea classeb classec classee gla glb glc cla vito sprinter',
    'mercedes': 'aclass bclass cclass eclass classea classeb classec classee gla glb glc cla vito sprinter',
    'ford': 'fiesta focus puma kuga mondeo fusion cmax smax ecosport transit',
    'opel': 'corsa astra mokka crossland grandland meriva zafira insignia combo',
    'toyota': 'yaris yariscross aygo aygox auris corolla chr rav4 prius verso',
    'fiat': '500 500l 500x panda punto grandepunto tipo doblo ducato',
    'nissan': 'micra juke qashqai xtrail leaf note',
    'hyundai': 'i10 i20 i30 kona tucson ix35 ioniq ioniq5',
    'kia': 'picanto rio ceed proceed stonic niro sportage',
    'seat': 'ibiza leon arona ateca alhambra',
    'skoda': 'fabia octavia superb kamiq karoq kodiaq scala',
    'mini': 'cooper hatch countryman clubman one',
    'suzuki': 'swift ignis vitara sx4 scross',
    'honda': 'jazz civic hrv crv',
    'mazda': '2 3 6 cx3 cx30 cx5 mazda2 mazda3 mazda6',
    'volvo': 'v40 v60 v70 xc40 xc60 xc90',
    'tesla': 'model3 modely',
}
COMMON={make:set(models.split()) for make,models in COMMON.items()}

def compact(value):
    return re.sub(r'[^a-z0-9]','',str(value).casefold())

def is_common(group):
    parts=str(group).split('/')
    if len(parts)<2:return False
    make,model=map(compact,parts[:2])
    return model in COMMON.get(make,set())

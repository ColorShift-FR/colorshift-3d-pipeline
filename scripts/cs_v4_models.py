"""Compatibility facade: active networks live in photo/ and model3d/."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from photo.network import VERSION,SIZE,VIEWS20,INDICES,cameras,photo_loss,PRIMARY,MAX_REFS,pose_features,PhotoV4,all_views
from model3d.network import MeshV3
from shared.encoder import Encoder
from cs_v3_models import PhotoV3

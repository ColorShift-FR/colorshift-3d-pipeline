"""Compatibility facade for the two separated learning objectives."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from shared.weak import canonical,mask_loss
from photo.learning import photo_match,weak_photo_loss
from model3d.learning import project,weak_mesh_loss

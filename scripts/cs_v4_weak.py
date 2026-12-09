"""Compatibility facade for the two separated learning objectives."""
from shared.weak import canonical,mask_loss
from photo.learning import photo_match,weak_photo_loss
from model3d.learning import project,weak_mesh_loss

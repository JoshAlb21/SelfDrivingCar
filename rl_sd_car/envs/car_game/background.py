"""Track bitmap and vectorized geometric collision/sensor queries."""
import numpy as np
import pygame


class Background(pygame.sprite.Sprite):
    def __init__(self, image_file, location):
        super().__init__()
        self.image = pygame.image.load(image_file)
        self.rect = self.image.get_rect(topleft=location)
        # Exact white is the drivable road in the original bitmap.
        # Pygame surfarray uses [x,y,channel]; store conventional [y,x].
        rgb = pygame.surfarray.array3d(self.image)
        self.road_mask = np.all(rgb == 255, axis=2).T.copy()
        self.height, self.width = self.road_mask.shape

    def are_road(self, x, y):
        """Return boolean mask on rounded pixel coordinates, outside = false."""
        x = np.rint(x).astype(np.int32)
        y = np.rint(y).astype(np.int32)
        inside = (x >= 0) & (y >= 0) & (x < self.width) & (y < self.height)
        return inside & self.road_mask[
            np.clip(y, 0, self.height - 1), np.clip(x, 0, self.width - 1)
        ]

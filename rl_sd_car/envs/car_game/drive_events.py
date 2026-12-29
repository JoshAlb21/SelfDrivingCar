"""Keyboard-to-physics control mapping (separate from RL actions)."""
import pygame


def keyboard_controls(pressed):
    """Return throttle, steer, brake, reset from a Pygame pressed-key state."""
    throttle = float(bool(pressed[pygame.K_UP])) - float(bool(pressed[pygame.K_DOWN]))
    steer = float(bool(pressed[pygame.K_LEFT])) - float(bool(pressed[pygame.K_RIGHT]))
    brake = bool(pressed[pygame.K_SPACE])
    reset = bool(pressed[pygame.K_BACKSPACE])
    return throttle, steer, brake, reset

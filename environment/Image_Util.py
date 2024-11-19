import os
import pygame as pg

root_dir = os.path.split(os.path.abspath(__file__))[0]

def load_image(file):
	
	"""loads an image, prepares it for play"""
	file = "./Environment/Imgs/" + str(file)

	try:
		surface = pg.image.load(file)
	except pg.error:
		raise SystemExit(f'Could not load image "{file}" {pg.get_error()}')
	return surface.convert()

def set_rect_pos(rect, x_pos, y_pos):
		
	rect.topleft = (x_pos, y_pos)
	rect.topright = (x_pos + rect.width, y_pos)
	rect.bottomleft = (x_pos, y_pos + rect.height)
	rect.bottomright = (x_pos + rect.width, y_pos + rect.height)
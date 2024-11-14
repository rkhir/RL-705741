import os
import pygame as pg

root_dir = os.path.split(os.path.abspath(__file__))[0]

def load_image(file):
	
	"""loads an image, prepares it for play"""
	file = "./Imgs/" + str(file)

	try:
		surface = pg.image.load(file)
	except pg.error:
		raise SystemExit(f'Could not load image "{file}" {pg.get_error()}')
	return surface.convert()
import random
import pygame as pg
import numpy as np

# Color Definitions
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
BLUE = (0, 0, 255)
GREEN = (0, 255, 0)

STATUS_COLOR = (50, 50, 50)
TEXT_COLOR = (255, 255, 255)


class World_Sprites:

    BLOCK_WIDTH = 10
    BLOCK_SIZE = 80

    WINDOW_WIDTH = BLOCK_WIDTH * BLOCK_SIZE

    def __init__(self, num_car_lanes, world_seed=0):

        # Total block height is the num car lanes, score block row,
        # goal lane, and start lane
        self.BLOCK_HEIGHT = (
            num_car_lanes + 3
        )  # Total Block Height of Screen

        self.WINDOW_HEIGHT = (
            self.BLOCK_HEIGHT * self.BLOCK_SIZE
        )  # Total Window Height in Pixels

        self.HIGHWAY_BLOCK_HEIGHT = (
            num_car_lanes + 1
        )  # Block Height of Highway Lanes

        self.HIGHWAY_HEIGHT = (
            self.HIGHWAY_BLOCK_HEIGHT * self.BLOCK_SIZE
        )  # Pixel Height of Highway Lanes

        self.SCREEN = pg.display.set_mode((self.WINDOW_WIDTH, self.WINDOW_HEIGHT))
        CLOCK = pg.time.Clock()

        self.agent_block_start = (5, self.HIGHWAY_BLOCK_HEIGHT)

        # Variable Declarations
        self.score = 0
        self.font = pg.font.Font(None, 36)

        # Initialize Surfaces
        # Game Surface will hold the highway the agent
        # will attempt to cross
        self.game_surface = pg.Surface((self.WINDOW_WIDTH, self.WINDOW_HEIGHT))

        # Status displays the episode parameters
        self.status_surface = pg.Surface((self.WINDOW_WIDTH, self.BLOCK_SIZE))

        # Blit applies the surfaces to the screen at the specified location
        # the status surface consumes 1 block row at the top and the highway
        # takes up the remainder of the window
        self.SCREEN.blit(self.status_surface, (0, 0))
        self.SCREEN.blit(self.game_surface, (0, self.BLOCK_SIZE))

        # Sprite Groups
        self.agent_group = pg.sprite.Group()
        self.highway_group = pg.sprite.Group()
        self.vehicle_group = pg.sprite.Group()

        # Fill groups with generated sprite objects
        self.initialize_agent()
        self.initialize_highway()
        self.initialize_vehicles(world_seed)

        # Display Groups
        self.draw_game_elements()
        self.draw_status_bar()
        pg.display.update()

    def update_world(self, agent_pos):

        # Update Agent Position
        self.agent.update_pos(
            agent_pos[0] * self.BLOCK_SIZE, agent_pos[1] * self.BLOCK_SIZE
        )

        # Update Vehicle Position
        for vehicle in self.vehicle_group:
            vehicle.update_pos()

        # Render New Positions
        self.draw_game_elements()

    def update_score(self):
        # Update Score Here
        pass

    # Draw the game elements: Highway squares, vehicles, and the agent
    def draw_game_elements(self):

        # Draw game elements on the game surface
        self.highway_group.draw(self.game_surface)
        self.vehicle_group.draw(self.game_surface)
        self.agent_group.draw(self.game_surface)

        # Apply game surface to the screen 1 block row from the top
        self.SCREEN.blit(self.game_surface, (0, self.BLOCK_SIZE))

    def draw_status_bar(self, score=0):

        self.status_surface.fill((50, 50, 50))
        score_text = f"Score: {score}"
        score_surface = self.font.render(score_text, True, (255, 255, 255))
        score_rect = score_surface.get_rect(midleft=(10, self.BLOCK_SIZE / 2))
        self.status_surface.blit(score_surface, score_rect)

        # Apply the status surface row flush with the top of the screen
        self.SCREEN.blit(self.status_surface, (0, 0))

    # Initializes the agent by calculating the pixel positions
    # based on the input starting block position.
    def initialize_agent(self):

        # X-Y positions converted to pixel values
        x_pos = self.agent_block_start[0] * self.BLOCK_SIZE
        y_pos = self.agent_block_start[1] * self.BLOCK_SIZE

        # Initialize agent
        agent = Agent_Block(x_pos, y_pos, self.BLOCK_SIZE)

        self.agent = agent
        self.agent_group.add(agent)

    def initialize_highway(self):
        for x_pos in range(0, self.WINDOW_WIDTH, self.BLOCK_SIZE):
            for y_pos in range(0, self.WINDOW_HEIGHT, self.BLOCK_SIZE):
                highway_block = Highway_Block(x_pos, y_pos, self.BLOCK_SIZE)
                self.highway_group.add(highway_block)

    # Create a vehicle for every car lane specified
    def initialize_vehicles(self, world_seed):
        for vehicle_number, y_pos in enumerate(
            range(self.BLOCK_SIZE, self.HIGHWAY_HEIGHT, self.BLOCK_SIZE)
        ):
            vehicle_block = MovingVehicle(
                y_pos,
                self.BLOCK_SIZE,
                self.BLOCK_WIDTH,
                self.HIGHWAY_BLOCK_HEIGHT,
                vehicle_number,
                world_seed,
                car_type=random.randint(0, 2),
            )
            self.vehicle_group.add(vehicle_block)
        self.num_vehicles = len(self.vehicle_group)

    # Checks if agent and any vehicle in the vehicle group occupy the same square
    def check_collisions(self):
        if pg.sprite.spritecollide(self.agent, self.vehicle_group, False):
            return True
        return False


class Agent_Block(pg.sprite.Sprite):
    """Class to represent the agent's location on the screen. The class can accept
    a new position and use update_pos in order to apply an action to the agents position
    """

    def __init__(self, x_pos, y_pos, BLOCK_SIZE):

        pg.sprite.Sprite.__init__(self)

        self.BLOCK_SIZE = BLOCK_SIZE

        # Load Image and Scale into a Block
        self.image = load_image("player.png").convert_alpha()
        self.image = pg.transform.scale(self.image, (BLOCK_SIZE, BLOCK_SIZE))

        # Set the rectangular position based on top left coordinate
        self.rect = self.image.get_rect()
        set_rect_pos(self.rect, x_pos, y_pos)

    def update_pos(self, x_pos, y_pos):
        set_rect_pos(self.rect, x_pos, y_pos)

    def get_block_pos(self):
        return (
            self.rect.centerx // self.BLOCK_SIZE,
            self.rect.centery // self.BLOCK_SIZE,
        )


class Highway_Block(pg.sprite.Sprite):
    """Class to represent block of highway that is a occupiable square for the agent."""

    def __init__(self, x_pos, y_pos, BLOCK_SIZE):

        pg.sprite.Sprite.__init__(self)

        self.image = load_image("highway_block.png").convert_alpha()
        self.image = pg.transform.scale(self.image, (BLOCK_SIZE, BLOCK_SIZE))

        self.rect = self.image.get_rect()

        set_rect_pos(self.rect, x_pos, y_pos)


# TODO: Better seeding
class MovingVehicle(pg.sprite.Sprite):
    """Class to represent a moving vehicle that the agent attempts to avoid.
    Vehicles move at a constant speed across the screen in one direction. If the
    vehicle reaches either side of the screen, they are reset to the opposite side"""

    images = None

    # Range to specify velocity in pixels/frame
    velocities = None
    VELOCITY_SEED = 42
    VEHICLE_SPEED_MIN = 30
    VEHICLE_SPEED_MAX = 50

    def __init__(self, y_pos, block_size, block_width, 
                 highway_block_height, vehicle_number, world_seed, car_type=0):

        # Set Image
        if self.velocities is None:
            num_cars = highway_block_height - 1
            self.seed_velocities(num_cars)

        self.vehicle_number = vehicle_number

        self.y_pos = y_pos

        super().__init__()

        # Set the window parameters
        self.BLOCK_SIZE = block_size
        self.BLOCK_WIDTH = block_width
        self.WINDOW_WIDTH = self.BLOCK_WIDTH * self.BLOCK_SIZE
        self.HIGHWAY_BLOCK_HEIGHT = highway_block_height

        # Random Seed
        random.seed(world_seed + y_pos)    # Uncomment and set if you want the same x position starts for every episode
        #random.seed()           # Cancel Seed Effect

        # Set Positions
        self.x_block_pos = random.randint(0, self.BLOCK_WIDTH - 1)
        self.y_block_pos = y_pos // self.BLOCK_SIZE

        self.x_pos = self.x_block_pos * self.BLOCK_SIZE

        # Set Image
        if self.images is None:
            self.load_shared_images(self.BLOCK_SIZE)

        self.car_type = car_type % len(self.images["right"])

        # Travel right for the first half of the highway lanes,
        # left for the remainders
        if self.y_block_pos <= self.HIGHWAY_BLOCK_HEIGHT // 2:
            self.direction = "left"
        else:
            self.direction = "right"
        self.image = self.images[self.direction][self.car_type]
        self.rect = self.image.get_rect()

        set_rect_pos(
            self.rect,
            self.x_block_pos * self.BLOCK_SIZE,
            self.y_block_pos * self.BLOCK_SIZE,
        )

        # Set Velocity, by default the car will go right in the +x direction.
        # If set to left, then the direction is reversed and the -x direction will be used
        self.velocity = self.velocities[vehicle_number-1]
        if self.direction == "left":
            self.velocity = -self.velocity

    def update_pos(self, is_agent_asking=False):

        # Apply Velocity
        x_pos = self.x_pos + self.velocity
        x_block_pos = x_pos // self.BLOCK_SIZE

        # Check if out of bounds
        # If x coordinate reaches the window width, reset to the left side of the screen
        if x_pos >= self.WINDOW_WIDTH:
            x_pos = 0
            x_block_pos = 0
        # If x coordinate reaches 0, reset to the right side of the screen
        elif x_pos <= 0:
            x_pos = self.WINDOW_WIDTH - self.BLOCK_SIZE
            x_block_pos = self.BLOCK_WIDTH - 1

        # Update position based on top-left Pixel coordinate of the vehicle square
        if is_agent_asking:
            return x_pos, x_block_pos
        self.x_pos = x_pos
        self.x_block_pos = x_block_pos

        set_rect_pos(
            self.rect,
            self.x_block_pos * self.BLOCK_SIZE,
            self.y_block_pos * self.BLOCK_SIZE,
        )

    def get_block_pos(self):
        return (self.x_block_pos, self.y_block_pos)

    # Class Methods
    @classmethod
    def load_shared_images(cls, BLOCK_SIZE):
        if cls.images is None:
            cls.images = {
                "right": [
                    pg.transform.scale(
                        load_image(f"car{i}.png").convert_alpha(),
                        (BLOCK_SIZE, BLOCK_SIZE),
                    )
                    for i in range(1, 4)
                ],
                "left": [
                    pg.transform.scale(
                        pg.transform.flip(
                            load_image(f"car{i}.png").convert_alpha(), True, False
                        ),
                        (BLOCK_SIZE, BLOCK_SIZE),
                    )
                    for i in range(1, 4)
                ],
            }

    # Class Methods
    @classmethod
    def seed_velocities(cls, NUM_CARS):
        if cls.velocities is None:
            random.seed(cls.VELOCITY_SEED)
            cls.velocities = np.random.randint(cls.VEHICLE_SPEED_MIN, 
                                            cls.VEHICLE_SPEED_MAX, 
                                            NUM_CARS)
            
    def get_danger_zone(self):
        next_x = self.x_pos + self.velocity
        return {
            'x_range': (min(self.x_pos, next_x), max(self.x_pos, next_x)),
            'y_pos': self.y_block_pos * self.BLOCK_SIZE,
            'velocity': self.velocity
        }

    def is_approaching(self, player_pos):
        if self.velocity > 0:
            return self.x_pos < player_pos[0]
        else:
            return self.x_pos > player_pos[0]


def load_image(file):
    """loads an image, prepares it for play"""
    file = "./Environment/Imgs/" + str(file)

    try:
        surface = pg.image.load(file)
    except pg.error:
        raise SystemExit(f'Could not load image "{file}" {pg.get_error()}')
    return surface.convert()


# Sets the block position based on the top left corner
def set_rect_pos(rect, x_pos, y_pos):

    rect.topleft = (x_pos, y_pos)
    rect.topright = (x_pos + rect.width, y_pos)
    rect.bottomleft = (x_pos, y_pos + rect.height)
    rect.bottomright = (x_pos + rect.width, y_pos + rect.height)

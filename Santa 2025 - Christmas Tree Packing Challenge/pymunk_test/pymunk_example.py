import pymunk
import pymunk.pyglet_util
import pyglet
from pyglet.window import key
from pyglet import gl
import math

# World coordinate bounds
WORLD_MIN = -30
WORLD_MAX = 30
WORLD_WIDTH = WORLD_MAX - WORLD_MIN
WORLD_HEIGHT = WORLD_MAX - WORLD_MIN

# Create window
window = pyglet.window.Window(800, 800, "Pymunk Example - Elastic Rectangle with Triangle and Octagon")

# Create pymunk space
space = pymunk.Space()
space.gravity = (0, -30)  # Adjusted for new coordinate system

# Custom draw options with transformation
class TransformedDrawOptions(pymunk.pyglet_util.DrawOptions):
    def __init__(self, window_width, window_height):
        super().__init__()
        self.window_width = window_width
        self.window_height = window_height
        self.scale = min(window_width / WORLD_WIDTH, window_height / WORLD_HEIGHT) * 0.9
        self.offset_x = window_width / 2
        self.offset_y = window_height / 2
        
    def transform_point(self, x, y):
        # Transform from world coordinates to screen coordinates
        screen_x = x * self.scale + self.offset_x
        screen_y = y * self.scale + self.offset_y
        return screen_x, screen_y

draw_options = TransformedDrawOptions(window.width, window.height)

# Create elastic rectangle boundaries (walls) using world coordinates
wall_elasticity = 0.95
wall_friction = 0.5
wall_thickness = 0.5

# Bottom wall
bottom = pymunk.Segment(space.static_body, (WORLD_MIN, WORLD_MIN), (WORLD_MAX, WORLD_MIN), wall_thickness)
bottom.elasticity = wall_elasticity
bottom.friction = wall_friction
space.add(bottom)

# Left wall
left = pymunk.Segment(space.static_body, (WORLD_MIN, WORLD_MIN), (WORLD_MIN, WORLD_MAX), wall_thickness)
left.elasticity = wall_elasticity
left.friction = wall_friction
space.add(left)

# Right wall
right = pymunk.Segment(space.static_body, (WORLD_MAX, WORLD_MIN), (WORLD_MAX, WORLD_MAX), wall_thickness)
right.elasticity = wall_elasticity
right.friction = wall_friction
space.add(right)

# Top wall
top = pymunk.Segment(space.static_body, (WORLD_MIN, WORLD_MAX), (WORLD_MAX, WORLD_MAX), wall_thickness)
top.elasticity = wall_elasticity
top.friction = wall_friction
space.add(top)

# Create triangle
triangle_mass = 10
triangle_size = 3
triangle_vertices = [(-triangle_size, -triangle_size), (triangle_size, -triangle_size), (0, triangle_size)]
triangle_moment = pymunk.moment_for_poly(triangle_mass, triangle_vertices)
triangle_body = pymunk.Body(triangle_mass, triangle_moment)
triangle_body.position = (-10, 10)
triangle_shape = pymunk.Poly(triangle_body, triangle_vertices)
triangle_shape.elasticity = 0.8
triangle_shape.friction = 0.5
triangle_shape.color = (255, 100, 100, 255)
space.add(triangle_body, triangle_shape)

# Create octagon
octagon_mass = 15
octagon_radius = 4
octagon_sides = 8
octagon_vertices = []
for i in range(octagon_sides):
    angle = 2 * math.pi * i / octagon_sides
    x = octagon_radius * math.cos(angle)
    y = octagon_radius * math.sin(angle)
    octagon_vertices.append((x, y))

octagon_moment = pymunk.moment_for_poly(octagon_mass, octagon_vertices)
octagon_body = pymunk.Body(octagon_mass, octagon_moment)
octagon_body.position = (10, 10)
octagon_shape = pymunk.Poly(octagon_body, octagon_vertices)
octagon_shape.elasticity = 0.8
octagon_shape.friction = 0.5
octagon_shape.color = (100, 100, 255, 255)
space.add(octagon_body, octagon_shape)

# Add some initial velocity to make it interesting
triangle_body.velocity = (5, 0)
octagon_body.velocity = (-3, 2)

@window.event
def on_draw():
    window.clear()
    space.debug_draw(draw_options)

@window.event
def on_key_press(symbol, modifiers):
    if symbol == key.SPACE:
        # Reset positions
        triangle_body.position = (-10, 10)
        triangle_body.velocity = (5, 0)
        triangle_body.angular_velocity = 0
        triangle_body.angle = 0
        
        octagon_body.position = (10, 10)
        octagon_body.velocity = (-3, 2)
        octagon_body.angular_velocity = 0
        octagon_body.angle = 0

def update(dt):
    # Update physics
    space.step(1/60.0)

# Schedule update
pyglet.clock.schedule_interval(update, 1/60.0)

# Run the application
if __name__ == '__main__':
    print("Press SPACE to reset positions")
    print("Close window to exit")
    pyglet.app.run()

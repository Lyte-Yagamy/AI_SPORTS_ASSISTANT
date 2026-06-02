def get_pixel(landmark, width, height):

    x = int(landmark.x * width)
    y = int(landmark.y * height)

    return x,y
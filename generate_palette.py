import argparse
import json
import os
import sys

import cairo
import colour
import loguru
import numpy


def sRGB_tuple_to_str(sRGB_tuple: tuple[int, int, int]) -> str:
    """
    Convert an sRGB tuple (R, G, B) to a hex string.
    
    Parameters
    ----------
    sRGB_tuple : tuple[int, int, int]
        Tuple of integers in the range 0-255 representing sRGB values.
    
    Returns
    -------
    str
        Hexadecimal string representation of the color (e.g., '#ff00aa').
    """
    return f"#{sRGB_tuple[0]:02x}{sRGB_tuple[1]:02x}{sRGB_tuple[2]:02x}"

def sRGB_str_to_tuple(sRGB_str: str) -> tuple[int, int, int]:
    """
    Convert a hex string to an sRGB tuple (R, G, B).
    
    Parameters
    ----------
    sRGB_str : str
        Hexadecimal string representation of the color (e.g., '#ff00aa' or 'ff00aa').
    
    Returns
    -------
    tuple[int, int, int]
        Tuple of integers in the range 0-255 representing sRGB values.
    """
    sRGB_str = sRGB_str.lstrip("#")
    sRGB_tuple = tuple(int(sRGB_str[i:i+2], 16) for i in (0, 2, 4))
    assert len(sRGB_tuple) == 3, "sRGB string must represent exactly 3 color channels"
    return sRGB_tuple


def closest_color(colors: numpy.ndarray, target: numpy.ndarray) -> tuple[numpy.ndarray, float, int]:
    """
    Find the closest color in a set to a target color using Euclidean distance.
    
    Parameters
    ----------
    colors : numpy.ndarray
        Array of shape (N, D) representing N colors in D-dimensional space.
    target : numpy.ndarray
        Array of shape (D,) representing the target color.
    
    Returns
    -------
    tuple[numpy.ndarray, float, int]
        Closest color, its distance to the target, and its index in the array.
    """
    distances = numpy.linalg.norm(colors - target, axis=1)
    closest_index = int(numpy.argmin(distances))
    return colors[closest_index], distances[closest_index], closest_index

def divide_line(p0, p1, n):
    """
    Divide a line segment between two points into n equal segments.
    
    Parameters
    ----------
    p0 : array-like
        Start point of the line segment.
    p1 : array-like
        End point of the line segment.
    n : int
        Number of segments to divide into (returns n+1 points).
    
    Returns
    -------
    numpy.ndarray
        Array of shape (n+1, D) of points along the line.
    """
    p0 = numpy.asarray(p0, dtype=float)
    p1 = numpy.asarray(p1, dtype=float)
    t = numpy.linspace(0.0, 1.0, n + 1)
    pts = p0[None, :] + t[:, None] * (p1 - p0)[None, :]
    return pts

def max_volume_cylinder_in_sphere_with_axis(a, b, c, r, eps=1e-12):
    """
    Maximum-volume right circular cylinder fully inside a sphere,
    with cylinder axis constrained to the line through points a and b.

    Returns a dict with:
      - radius: cylinder radius
      - half_height: cylinder half-height
      - height: cylinder height
      - axis_unit: unit direction of the axis (from a to b)
      - center_on_axis: point p0 (closest point on axis to sphere center)
      - end1, end2: cylinder axis endpoints (p0 ± half_height * axis_unit)
      - d: distance from sphere center to axis
    """
    a = numpy.asarray(a, dtype=float).reshape(3)
    b = numpy.asarray(b, dtype=float).reshape(3)
    c = numpy.asarray(c, dtype=float).reshape(3)
    r = float(r)

    ab = b - a
    L = numpy.linalg.norm(ab)
    if L < eps:
        raise ValueError("Axis is undefined: points a and b are (almost) identical.")

    u = ab / L  # unit axis direction

    # Closest point on axis to center: projection of (c-a) onto u
    t0 = numpy.dot(c - a, u)
    p0 = a + t0 * u

    # Distance from center to axis
    d = numpy.linalg.norm(c - p0)

    if d >= r - eps:
        # No positive-radius cylinder with positive height fits
        return {
            "radius": 0.0,
            "half_height": 0.0,
            "height": 0.0,
            "axis_unit": u,
            "center_on_axis": p0,
            "end1": p0.copy(),
            "end2": p0.copy(),
            "d": d,
        }

    R2 = r*r - d*d  # squared available radius in perpendicular cross-section at p0

    # Maximum-volume cylinder under constraint radius^2 + half_height^2 = R2
    radius = numpy.sqrt((2.0 / 3.0) * R2)
    half_h = numpy.sqrt((1.0 / 3.0) * R2)

    end1 = p0 - half_h * u
    end2 = p0 + half_h * u

    return {
        "radius": radius,
        "half_height": half_h,
        "height": 2.0 * half_h,
        "axis_unit": u,
        "center_on_axis": p0,
        "end1": end1,
        "end2": end2,
        "d": d,
    }

def points_in_cylinder(P, A, B, r, inclusive=True, eps=0.0) -> numpy.ndarray | bool:
    """
    Determine if points are inside a finite cylinder defined by axis AB and radius r.
    
    Parameters
    ----------
    P : array-like
        Points to test, shape (N,3) or (3,).
    A, B : array-like
        Endpoints of the cylinder axis, each shape (3,).
    r : float
        Cylinder radius.
    inclusive : bool, optional
        If True, include points on the boundary. Default is True.
    eps : float, optional
        Numerical tolerance (applied in squared distance). Default is 0.0.
    
    Returns
    -------
    mask : bool or numpy.ndarray
        Boolean mask of shape (N,) or bool if input is a single point.
    """
    P = numpy.asarray(P, dtype=float)
    A = numpy.asarray(A, dtype=float)
    B = numpy.asarray(B, dtype=float)

    single = (P.ndim == 1)
    if single:
        P = P[None, :]

    v = B - A
    vv = numpy.dot(v, v)
    if vv == 0:
        raise ValueError("A and B must be distinct (non-zero axis length).")

    w = P - A  # (N,3)
    t = (w @ v) / vv  # (N,)

    # between caps
    if inclusive:
        cap_ok = (t >= 0.0) & (t <= 1.0)
    else:
        cap_ok = (t > 0.0) & (t < 1.0)

    # radial distance to axis
    closest = A + t[:, None] * v
    d2 = numpy.sum((P - closest) ** 2, axis=1)
    r2 = r * r

    if inclusive:
        rad_ok = d2 <= (r2 + eps)
    else:
        rad_ok = d2 < (r2 - eps)

    inside = cap_ok & rad_ok
    return bool(inside[0]) if single else inside

def regular_polygon_vertices(vertex0, center, p, n_sides, dtype=float, atol=1e-10):
    """
    Return all vertices of a regular n-gon in 3D given one vertex, the center, a normal-defining point, and the number of sides.

    Parameters
    ----------
    vertex0 : array-like
        One vertex of the polygon (shape (3,)).
    center : array-like
        Center of the polygon (shape (3,)).
    p : array-like
        Point defining the normal via n = (p - center).
    n_sides : int
        Number of polygon sides (>= 3).
    dtype : type, optional
        Data type for computation. Default is float.
    atol : float, optional
        Absolute tolerance for numerical checks. Default is 1e-10.

    Returns
    -------
    vertices : numpy.ndarray
        Array of shape (n_sides, 3), ordered counterclockwise around +n (right-hand rule),
        with vertices[0] being vertex0 (up to numerical tolerance).
    """
    vertex0 = numpy.asarray(vertex0, dtype=dtype).reshape(3)
    center  = numpy.asarray(center,  dtype=dtype).reshape(3)
    p       = numpy.asarray(p,       dtype=dtype).reshape(3)

    if int(n_sides) != n_sides or n_sides < 3:
        raise ValueError("n_sides must be an integer >= 3")
    n_sides = int(n_sides)

    n = p - center
    n_norm = numpy.linalg.norm(n)
    if n_norm < atol:
        raise ValueError("p must be different from center so the normal is well-defined")
    n = n / n_norm

    r = vertex0 - center

    # Ensure r lies in the polygon plane by removing any component along the normal (robust to small noise)
    r_plane = r - numpy.dot(r, n) * n
    R = numpy.linalg.norm(r_plane)
    if R < atol:
        raise ValueError("vertex0 must not coincide with center (radius must be > 0)")
    u = r_plane / R  # first in-plane unit axis

    v = numpy.cross(n, u)  # second in-plane unit axis (right-hand rule around +n)
    v_norm = numpy.linalg.norm(v)
    if v_norm < atol:
        raise ValueError("Degenerate configuration: cannot build an in-plane basis")
    v = v / v_norm

    angles = (2.0 * numpy.pi / n_sides) * numpy.arange(n_sides, dtype=dtype)
    cos_a = numpy.cos(angles)
    sin_a = numpy.sin(angles)

    vertices = center + R * (cos_a[:, None] * u[None, :] + sin_a[:, None] * v[None, :])

    # Optional: snap first vertex to the provided vertex0 if extremely close (purely cosmetic)
    if numpy.linalg.norm(vertices[0] - vertex0) <= 100.0 * atol:
        vertices[0] = vertex0

    return vertices


def closest_point_on_line(A, B, C):
    """
    Returns the closest point on the infinite line AB to point C.

    Parameters
    ----------
    A : array-like, shape (3,)
        First point defining the line.
    B : array-like, shape (3,)
        Second point defining the line.
    C : array-like, shape (3,)
        Point to which the closest point on the line is sought.

    Returns
    -------
    P : numpy.ndarray, shape (3,)
        Closest point on the line AB to point C.
    t : float
        Projection scalar (position along AB).
    """
    
    A = numpy.asarray(A, dtype=float)
    B = numpy.asarray(B, dtype=float)
    C = numpy.asarray(C, dtype=float)
    
    AB = B - A
    AC = C - A
    
    denominator = numpy.dot(AB, AB)
    
    if denominator == 0:
        raise ValueError("Points A and B must not be identical.")
    
    t = numpy.dot(AC, AB) / denominator
    P = A + t * AB
    
    return P, t


def render_colorspace(colors_sRGB_float: numpy.ndarray, colors_CAM16UCS: numpy.ndarray, output_path: str, sphere: dict | None = None, cylinder: dict | None = None, palette: dict | None = None, L_A: float = 125, Y_b: float = 20, XYZ_white: numpy.ndarray | None = None):
    with cairo.SVGSurface(output_path, 1024, 1024) as surface:
        context = cairo.Context(surface)
        context.set_source_rgb(0.55, 0.53, 0.53)
        context.paint()
        idx = numpy.arange(colors_sRGB_float.shape[0])
        rng = numpy.random.default_rng(seed=2106)
        rng.shuffle(idx)

        distances = None
        if sphere is not None:
            distances = numpy.linalg.norm(colors_CAM16UCS - sphere["center"], axis=1)

        cylinder_points = None
        if cylinder is not None:
            cylinder_points = points_in_cylinder(colors_CAM16UCS, cylinder["end1"], cylinder["end2"], cylinder["radius"])
        for j in range(0, colors_sRGB_float.shape[0], 16 ** 2):
            i = idx[j]
            color = colors_sRGB_float[i]
            context.set_source_rgb(color[0], color[1], color[2])
            x, y, z = colors_CAM16UCS[i]
            x /= 100
            y /= 100
            z /= 100
            X = (x - y) * (3 ** 0.5 / 2)
            Y = (x + y) * 0.5 - z
            context.arc(X * 512 + 256, Y * 512 + 384, 1, 0, 2 * numpy.pi)
            if distances is not None and sphere is not None:
                if distances[i] > sphere["radius"]:
                    context.set_source_rgba(0.43, 0.41, 0.43, 0.25)
            if cylinder is not None and cylinder_points is not None:
                assert type(cylinder_points) is numpy.ndarray
                if not cylinder_points[i]:
                    context.set_source_rgba(0.43, 0.41, 0.43, 0.25)
            if palette is not None:
                    context.set_source_rgba(0.43, 0.41, 0.43, 0.25)
            context.fill()
        if palette is not None and XYZ_white is not None:
            for key in palette:
                color_data = palette[key]
                color = color_data["sRGB_tuple"]
                context.set_source_rgb(color[0], color[1], color[2])
                color_CAM16 = colour.XYZ_to_CAM16(colour.sRGB_to_XYZ(color_data["sRGB_tuple"]) * 100, L_A=L_A, Y_b=Y_b, XYZ_w=XYZ_white)
                color_CAM16UCS = colour.JMh_CAM16_to_CAM16UCS(numpy.array([color_CAM16.J, color_CAM16.M, color_CAM16.h]))

                x, y, z = color_CAM16UCS
                x /= 100
                y /= 100
                z /= 100
                X = (x - y) * (3 ** 0.5 / 2)
                Y = (x + y) * 0.5 - z
                context.arc(X * 512 + 256, Y * 512 + 384, 4, 0, 2 * numpy.pi)
                context.fill()


def render_palette(palette: list, output_directory: str, grey_levels: int, hues: int, grey_levels_list: list, grey_levels_sRGB_list: list, L_A: float, Y_b: float, XYZ_white: numpy.ndarray | None = None, labels: bool = True) -> dict:
    palette_data = {}
    with cairo.SVGSurface(os.path.join(output_directory, f"palette_{grey_levels}_{hues}_{L_A}_{Y_b}{'_labels' if labels else ''}.svg"), 1024, 1024) as surface:
        context = cairo.Context(surface)
        # background is grey level list
        background_color = sRGB_str_to_tuple(grey_levels_sRGB_list[grey_levels // 2])
        context.set_source_rgb(background_color[0] / 255.0, background_color[1] / 255.0, background_color[2] / 255.0)
        context.paint()

        # draw grey levels as rectangles
        for i, (grey_level, grey_sRGB) in enumerate(zip(grey_levels_list, grey_levels_sRGB_list)):
            palette_data[f"grey_level_{str(i).zfill(2)}"] = {
                "sRGB_str": grey_sRGB,
                "sRGB_tuple": tuple(round(c / 255., 2) for c in sRGB_str_to_tuple(grey_sRGB)),
            }

            color = sRGB_str_to_tuple(grey_sRGB)
            context.set_source_rgb(color[0] / 255.0, color[1] / 255.0, color[2] / 255.0)
            context.rectangle(0, i * (1024 / grey_levels), 1024 / grey_levels, 1024 / grey_levels)
            context.fill_preserve()
            context.set_source_rgb(background_color[0] / 255.0, background_color[1] / 255.0, background_color[2] / 255.0)
            context.set_line_width(8)
            context.stroke()
            if labels:
                context.move_to(16, i * (1024 / grey_levels) + 32)
                if i <= grey_levels // 2:
                    font_color = sRGB_str_to_tuple(grey_levels_sRGB_list[-1])
                    context.set_source_rgb(font_color[0] / 255.0, font_color[1] / 255.0, font_color[2] / 255.0)
                else:
                    font_color = sRGB_str_to_tuple(grey_levels_sRGB_list[0])
                    context.set_source_rgb(font_color[0] / 255.0, font_color[1] / 255.0, font_color[2] / 255.0)
                context.select_font_face("Bahnschrift", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
                context.set_font_size(10)
                context.show_text(f"{grey_sRGB}")
                context.move_to(16, i * (1024 / grey_levels) + 48)
                context.show_text(f"{' '.join(map(str, numpy.round(grey_level, 2)))}")
                context.move_to(16, i * (1024 / grey_levels) + 64)
                context.show_text(f"{' '.join(map(str, numpy.round(colour.CAM16UCS_to_JMh_CAM16(grey_level), 2)))}")

        for i, (colorful_color, colorful_color_sRGB, colorful_color_JMh) in enumerate(palette):
            # index to coordinates
            r = i // hues + 1
            c = i % hues

            palette_data[f"color_level_{str(r).zfill(2)}_{str(c).zfill(2)}"] = {
                "sRGB_str": colorful_color_sRGB,
                "sRGB_tuple": tuple(round(c / 255., 2) for c in sRGB_str_to_tuple(colorful_color_sRGB)),
            }

            offset_x = (1024 / grey_levels) * 1.5
            x = offset_x + c * ((1024 - offset_x) / hues)
            y = r * (1024 / grey_levels) + (1024 / grey_levels) / 2

            context.set_source_rgb(background_color[0] / 255.0, background_color[1] / 255.0, background_color[2] / 255.0)
            context.arc(x, y, 64, 0, 2 * numpy.pi)
            context.fill()
            color = sRGB_str_to_tuple(colorful_color_sRGB)
            context.set_source_rgb(color[0] / 255.0, color[1] / 255.0, color[2] / 255.0)
            context.arc(x, y, 48, 0, 2 * numpy.pi)
            context.fill()
            
            if labels:
                context.move_to(x - 24, y - 12)
                if r <= grey_levels // 2:
                    font_color = sRGB_str_to_tuple(grey_levels_sRGB_list[-1])
                    context.set_source_rgb(font_color[0] / 255.0, font_color[1] / 255.0, font_color[2] / 255.0)
                else:
                    font_color = sRGB_str_to_tuple(grey_levels_sRGB_list[0])
                    context.set_source_rgb(font_color[0] / 255.0, font_color[1] / 255.0, font_color[2] / 255.0)
                context.select_font_face("Bahnschrift", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
                context.set_font_size(6)
                context.show_text(f"{colorful_color_sRGB}")
                context.move_to(x - 24, y + 4)
                context.show_text(f"{' '.join(map(str, numpy.round(colorful_color, 2)))}")
                context.move_to(x - 24, y + 20)
                context.show_text(f"M = {numpy.round(colorful_color_JMh, 2)}")
    return palette_data


def main(grey_levels: int, hues: int, L_A: float = 64, Y_b: float = 20, output_directory: str = "data"):
    """
    Generate a palette of colors optimized for perceptual uniformity and export as SVG and JSON.
    
    Parameters
    ----------
    grey_levels : int
        Number of non-colorful (grey) levels in the palette.
    hues : int
        Number of hues (colorful primitives) in the palette.
    L_A : float, optional
        Adapting field luminance in cd/m^2. Default is 64.
    Y_b : float, optional
        Background relative luminance in cd/m^2. Default is 20.
    output_directory : str, optional
        Output directory for palette files (SVG and JSON). Default is "data".
    """
    colors_sRGB_int = numpy.indices((256, 256, 256)).reshape(3, -1).T
    colors_sRGB_float = colors_sRGB_int / 255.

    white_XYZ = colour.sRGB_to_XYZ(numpy.array([1., 1., 1.])) * 100
    colors_XYZ = colour.sRGB_to_XYZ(colors_sRGB_float) * 100
    colors_CAM16 = colour.XYZ_to_CAM16(colors_XYZ, white_XYZ, L_A=L_A, Y_b=Y_b)
    assert type(colors_CAM16.J) is numpy.ndarray
    assert type(colors_CAM16.M) is numpy.ndarray
    assert type(colors_CAM16.h) is numpy.ndarray
    colors_CAM16_JMh = numpy.vstack((colors_CAM16.J, colors_CAM16.M, colors_CAM16.h)).T
    colors_CAM16UCS = colour.JMh_CAM16_to_CAM16UCS(colors_CAM16_JMh)



    grey = numpy.mean(colors_CAM16UCS, axis=0)
    loguru.logger.info(f"Grey: {grey}")
    grey_prime, grey_prime_distance, grey_prime_index = closest_color(colors_CAM16UCS, grey)
    loguru.logger.info(f"Grey prime: {grey_prime}, distance: {grey_prime_distance}, index: {grey_prime_index}")
    loguru.logger.info(f"Grey prime sRGB: {sRGB_tuple_to_str(tuple(colors_sRGB_int[grey_prime_index]))}")

    white = numpy.array([100., grey_prime[1], grey_prime[2]])
    white_prime, white_prime_distance, white_prime_index = closest_color(colors_CAM16UCS, white)
    loguru.logger.info(f"White prime: {white_prime}, distance: {white_prime_distance}, index: {white_prime_index}")
    loguru.logger.info(f"White prime sRGB: {sRGB_tuple_to_str(tuple(colors_sRGB_int[white_prime_index]))}")

    if grey_prime[0] < white_prime[0] / 2:
        raise NotImplementedError("Grey prime is too dark, needs adjustment of White prime. Not implemented yet.")
    else:
        black = numpy.array([grey_prime[0] - (white_prime[0] - grey_prime[0]), grey_prime[1], grey_prime[2]])
        black_prime, black_prime_distance, black_prime_index = closest_color(colors_CAM16UCS, black)
        loguru.logger.info(f"Black prime: {black_prime}, distance: {black_prime_distance}, index: {black_prime_index}")
        loguru.logger.info(f"Black prime sRGB: {sRGB_tuple_to_str(tuple(colors_sRGB_int[black_prime_index]))}")


        segments = divide_line(white_prime, black_prime, grey_levels - 1)
        grey_levels_list = list()
        grey_levels_sRGB_list = list()
        for i in range(grey_levels):
            grey_level, grey_level_distance, grey_level_index = closest_color(colors_CAM16UCS, segments[i])
            if i == 0:
                loguru.logger.info(f"Grey level {i}, {grey_level}: {sRGB_tuple_to_str(tuple(colors_sRGB_int[grey_level_index]))} (white prime), distance: {grey_level_distance}")
            elif i == grey_levels - 1:
                loguru.logger.info(f"Grey level {i}, {grey_level}: {sRGB_tuple_to_str(tuple(colors_sRGB_int[grey_level_index]))} (black prime), distance: {grey_level_distance}")
            else:
                loguru.logger.info(f"Grey level {i}, {grey_level}: {sRGB_tuple_to_str(tuple(colors_sRGB_int[grey_level_index]))}, distance: {grey_level_distance}")
            grey_levels_list.append(grey_level)
            grey_levels_sRGB_list.append(sRGB_tuple_to_str(tuple(colors_sRGB_int[grey_level_index])))

        r = numpy.linalg.norm(grey_levels_list[grey_levels // 2] - grey_levels_list[0])
        gamut = max_volume_cylinder_in_sphere_with_axis(grey_levels_list[1], grey_levels_list[-2], grey_levels_list[grey_levels // 2], r)

        valid_points = points_in_cylinder(colors_CAM16UCS, gamut["end1"], gamut["end2"], gamut["radius"])
        loguru.logger.info(f"Number of valid colors in gamut: {numpy.sum(valid_points)}")

        colors_sRGB_int_valid = colors_sRGB_int[valid_points]
        colors_CAM16UCS_valid = colors_CAM16UCS[valid_points]
        colors_CAM16_JMh_valid = colors_CAM16_JMh[valid_points]

        # most colorful color in gamut
        colorfullness = colors_CAM16_JMh_valid[:, 1]
        loguru.logger.info(f"length of colorfullness: {len(colorfullness)}, expected: {numpy.sum(valid_points)}")
        most_colorful_index = int(numpy.argmax(colorfullness))
        loguru.logger.info(f"index of most colorful color in gamut: {most_colorful_index}, colorfulness: {colorfullness[most_colorful_index]}")
        loguru.logger.info(f"Most colorful color in gamut, {colors_CAM16UCS_valid[most_colorful_index]}: {sRGB_tuple_to_str(tuple(colors_sRGB_int_valid[most_colorful_index]))}, colorfulness: {colorfullness[most_colorful_index]}")

        most_colorful_color = colors_CAM16UCS_valid[most_colorful_index]

        tmp, _ = closest_point_on_line(grey_levels_list[0], grey_levels_list[-1], most_colorful_color)
        loguru.logger.info(f"Closest point on line between white and black prime to most colorful color: {tmp}, distance: {numpy.linalg.norm(tmp - most_colorful_color)}")
        most_colorful_colors = regular_polygon_vertices(most_colorful_color, tmp, grey_levels_list[0], hues)

        colorful_primitives = list()
        for i in range(hues):
            colorful_color, colorful_color_distance, colorful_color_index = closest_color(colors_CAM16UCS_valid, most_colorful_colors[i])
            loguru.logger.info(f"Hue {i}, colorful color {colorful_color}: {sRGB_tuple_to_str(tuple(colors_sRGB_int_valid[colorful_color_index]))}, distance: {colorful_color_distance}, colorfulness: {colors_CAM16_JMh_valid[colorful_color_index, 1]}")
            colorful_primitives.append(colorful_color)

        palette = list()
        for gl in grey_levels_list[1:-1]:
            for cp in colorful_primitives:
                factor = cp[0] - gl[0]
                adjustment = factor * gamut["axis_unit"]
                cp_adjusted = cp + adjustment
                loguru.logger.info(f"Adjusting colorful primitive {cp} by {adjustment} to be more aligned with grey level {gl}, resulting in {cp_adjusted}")
                colorful_color, colorful_color_distance, colorful_color_index = closest_color(colors_CAM16UCS_valid, cp_adjusted)
                loguru.logger.info(f"Grey {gl}, colorful color {colorful_color}: {sRGB_tuple_to_str(tuple(colors_sRGB_int_valid[colorful_color_index]))}, distance: {colorful_color_distance}, colorfulness: {colors_CAM16_JMh_valid[colorful_color_index, 1]}")
                palette.append((colorful_color, sRGB_tuple_to_str(tuple(colors_sRGB_int_valid[colorful_color_index])), colors_CAM16_JMh_valid[colorful_color_index, 1]))

        # export palette and grey levels as SVG with sRGB as str and CAM16JMh and CAM16UCS values
        os.makedirs(output_directory, exist_ok=True)
        
        palette_data = render_palette(palette, output_directory, grey_levels, hues, grey_levels_list, grey_levels_sRGB_list, L_A, Y_b, XYZ_white=white_XYZ)
        render_palette(palette, output_directory, grey_levels, hues, grey_levels_list, grey_levels_sRGB_list, L_A, Y_b, XYZ_white=white_XYZ, labels=False)
        
        with open(os.path.join(output_directory, f"palette_{grey_levels}_{hues}_{L_A}_{Y_b}.json"), "w") as output_handle:
            json.dump(palette_data, output_handle, indent=4)

        render_colorspace(colors_sRGB_float, colors_CAM16UCS, os.path.join(output_directory, f"colorspace_full_gamut_{grey_levels}_{hues}_{L_A}_{Y_b}.svg"))
        render_colorspace(colors_sRGB_float, colors_CAM16UCS, os.path.join(output_directory, f"colorspace_sphere_gamut_{grey_levels}_{hues}_{L_A}_{Y_b}.svg"), sphere={"center": grey_levels_list[grey_levels // 2], "radius": numpy.linalg.norm(grey_levels_list[grey_levels // 2] - grey_levels_list[0])})
        render_colorspace(colors_sRGB_float, colors_CAM16UCS, os.path.join(output_directory, f"colorspace_cylinder_gamut_{grey_levels}_{hues}_{L_A}_{Y_b}.svg"), sphere={"center": grey_levels_list[grey_levels // 2], "radius": numpy.linalg.norm(grey_levels_list[grey_levels // 2] - grey_levels_list[0])}, cylinder={"end1": grey_levels_list[1], "end2": grey_levels_list[-2], "radius": gamut["radius"]})
        render_colorspace(colors_sRGB_float, colors_CAM16UCS, os.path.join(output_directory, f"colorspace_palette_{grey_levels}_{hues}_{L_A}_{Y_b}.svg"), sphere={"center": grey_levels_list[grey_levels // 2], "radius": numpy.linalg.norm(grey_levels_list[grey_levels // 2] - grey_levels_list[0])}, cylinder={"end1": grey_levels_list[1], "end2": grey_levels_list[-2], "radius": gamut["radius"]}, palette=palette_data, L_A=L_A, Y_b=Y_b, XYZ_white=white_XYZ)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a palette of colors optimized for perceptual uniformity.")
    parser.add_argument("--grey-levels", type=int, default=7, help="Number of non-colorful colors in palette.")
    parser.add_argument("--hues", type=int, default=8, help="Number of hues in palette.")
    parser.add_argument("--L_A", type=float, default=318.31, help="Adapting field luminance in cd/m^2.")
    parser.add_argument("--Y_b", type=float, default=20, help="Background relative luminance in cd/m^2.")
    parser.add_argument("--output-directory", type=str, default="data", help="Output directory for palette files (svg and json).")
    parser.add_argument("--log-level", type=str, default="INFO", help="Log level (e.g., DEBUG, INFO, WARNING, ERROR).")
    loguru.logger.remove()
    loguru.logger.add(sys.stdout, level=parser.parse_args().log_level.upper())
    args = parser.parse_args()
    main(args.grey_levels, args.hues, args.L_A, args.Y_b, args.output_directory)

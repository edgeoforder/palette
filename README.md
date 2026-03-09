# Color Palette

## Rationale

When designing interfaces, I treat color as a computational resource rather than decoration. The objective is minimal cognitive noise with maximal semantic throughput: an interface should remain visually quiet, yet surface information efficiently—both on demand and pre-attentively. To achieve this, I developed a palette generation script instead of selecting colors heuristically. The palette must satisfy strict constraints: it cannot be arbitrary; it must be sufficiently expressive to encode complex states, yet compact enough for users to internalize stable color–meaning mappings. Visual saliency must scale with informational priority, ensuring that attention is allocated purposefully, not accidentally. Finally, aesthetic coherence is not a luxury but a functional requirement—harmonic colors that can be freely combined without breaking the system enable generative flexibility, theming, and composability.

## Approach

The construction operates in CAM16-UCS, a perceptually uniform color space in which Euclidean distance approximates perceived difference, allowing color relationships to be defined quantitatively instead of heuristically. Because real-world viewing conditions are rarely calibrated, the system constrains itself to the discretized sRGB space as a pragmatic approximation of the dominant display environment. At the same time, key perceptual parameters remain adjustable: the adapting field luminance (L_A), the background relative luminance (Y_b), and the number of gray levels and hues are user-defined. Defaults are provided.

![discretized sRGB color space (randomly sampled)](assets/color_space_full_gamut.png)

The process begins by computing the mean of all admissible colors, which serves as a statistical neutral point. From this neutral reference, two extrema are constructed: a color with maximal lightness and identical chromatic opponent coordinates, and a color with minimal lightness defined symmetrically such that its perceptual distance to the neutral point equals that of the maximal lightness color, measured in CAM16-UCS. Any constructed color that falls outside discretized sRGB is projected to the nearest realizable color using perceptual distance. These two extrema—functionally white and black—form a balanced axis in perceptual space. The gray levels are positioned along the line segment connecting them, establishing a controlled lightness hierarchy grounded in geometric symmetry rather than convention.

![discretized sRGB color space (sphere highlighted)](assets/color_space_spherical_gamut.png)

To preserve structural dominance, all colors lying outside a sphere centered at the neutral point, with radius equal to the distance between neutral and maximal lightness, are discarded. This constraint ensures that no chromatic color can exceed the saliency of black or white relative to neutral. The extremes remain perceptually authoritative, and the palette operates within a strictly bounded saliency envelope.

![discretized sRGB color space (cylinder highlighted)](assets/color_space_cylindrical_gamut.png)

Within this envelope, chromatic expressiveness is maximized. The neutral axis is divided into a user-specified number of gray levels. A cylinder is then defined whose axis spans from the second-lightest to the second-darkest gray level. Its radius is chosen as large as possible while remaining inscribed within the previously defined sphere. The palette colors lie on the mantle of this cylinder. This construction guarantees that chromatic colors achieve maximal possible saliency with respect to the gray structure, without violating the established perceptual hierarchy.

![discretized sRGB color space (palette highlighted)](assets/color_space_palette.png)

For each interior gray level, the circular cross-section of the cylinder is divided into a user-specified number of hues. One hue is aligned with the point of maximal chroma on that circle, and the remaining hues are distributed at equal angular intervals. Because CAM16-UCS approximates perceptual uniformity, equal angular spacing translates into approximately equal perceptual separation. The result is rotational symmetry in chromatic space and maximal mutual distinctness between hues.

![resulting palette](assets/palette.png)

## Usage

The palette generation script accepts parameters for the adapting field luminance (L_A), background relative luminance (Y_b), number of gray levels, and number of hues per gray level. Some diagonstic visualizations in SVG format and JSON file containing the color values in sRGB as string and tuple are outputed to a specified directory (made if it does not exist).

For example, to generate a palette with 7 gray levels and 8 hues per gray level, with an adapting field luminance of 318.13 and background relative luminance of 20 (also the defaults), run:
```bash
uv run main.py --output-directory=data --L_A=318.13 --Y_b=20 --grey-levels=7 --hues-per-gray=8 --log-level=info
```

The structure of the JSON output is as follows:
```json
{
 # a list of either grey_level_xx or color_level_xx_yy where xx is the grey level and yy is the hue index, ordered from light to dark and from smallest hue angle to largest
 "grey_level_02": { 
        "sRGB_str": "#afabab", # the sRGB color as a hex string
        "sRGB_tuple": [ # the sRGB color as a tuple of normalized values between 0 and 1
            0.69,
            0.67,
            0.67
        ]
    }
}
```

## References

- [sRGB gamut](https://en.wikipedia.org/wiki/SRGB)
- [CIECAM16-UCS](https://cie.co.at/publications/cie-2016-colour-appearance-model-colour-management-systems-ciecam16)
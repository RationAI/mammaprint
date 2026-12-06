/* Integrate mapped output cell polygons over original piecewise-constant RGB. */
#include <math.h>
#include <stddef.h>
#include <stdint.h>

struct point {
    double x;
    double y;
};

enum { MAX_VERTICES = 12, MAX_PLANES = 5, SIDE = 50 };

static int clip(
    const struct point *input, int count, struct point *output,
    int axis, double edge, double sign
) {
    int keep = 0;
    if (count == 0) return 0;
    struct point previous = input[count - 1];
    double p = sign * ((axis == 0 ? previous.x : previous.y) - edge);
    for (int j = 0; j < count; ++j) {
        struct point current = input[j];
        double c = sign * ((axis == 0 ? current.x : current.y) - edge);
        if ((p >= 0.0) != (c >= 0.0)) {
            double fraction = p / (p - c);
            if (keep == MAX_VERTICES) return -1;
            output[keep++] = (struct point){
                previous.x + fraction * (current.x - previous.x),
                previous.y + fraction * (current.y - previous.y)
            };
        }
        if (c >= 0.0) {
            if (keep == MAX_VERTICES) return -1;
            output[keep++] = current;
        }
        p = c;
        previous = current;
    }
    return keep;
}

static double pixel_overlap(const struct point *polygon, int x, int y) {
    struct point a[MAX_VERTICES], b[MAX_VERTICES];
    for (int j = 0; j < 4; ++j)
        a[j] = (struct point){polygon[j].x - x, polygon[j].y - y};
    int size = clip(a, 4, b, 0, 0.0, +1.0);
    if (size < 0) return NAN;
    size = clip(b, size, a, 0, 1.0, -1.0);
    if (size < 0) return NAN;
    size = clip(a, size, b, 1, 0.0, +1.0);
    if (size < 0) return NAN;
    size = clip(b, size, a, 1, 1.0, -1.0);
    if (size < 0) return NAN;
    double cross_sum = 0.0;
    for (int j = 2; j < size; ++j) {
        struct point p = {a[j - 1].x - a[0].x, a[j - 1].y - a[0].y};
        struct point q = {a[j].x - a[0].x, a[j].y - a[0].y};
        cross_sum += p.x * q.y - q.x * p.y;
    }
    return 0.5 * fabs(cross_sum);
}

static int integrate_cell(
    const uint8_t *rgb, int width, int height, int nplanes,
    const struct point *polygon, double expected, double values[MAX_PLANES][3],
    double *maximum_error
) {
    double min_x = polygon[0].x, max_x = min_x;
    double min_y = polygon[0].y, max_y = min_y;
    for (int j = 1; j < 4; ++j) {
        min_x = fmin(min_x, polygon[j].x);
        max_x = fmax(max_x, polygon[j].x);
        min_y = fmin(min_y, polygon[j].y);
        max_y = fmax(max_y, polygon[j].y);
    }
    if (min_x < 0 || min_y < 0 || max_x > width || max_y > height) return 1;
    double covered = 0.0;
    for (int y = (int)floor(min_y); y < (int)ceil(max_y); ++y) {
        for (int x = (int)floor(min_x); x < (int)ceil(max_x); ++x) {
            double w = pixel_overlap(polygon, x, y);
            if (!isfinite(w) || w > 1.0 + 1e-10) return 2;
            if (!w) continue;
            covered += w;
            for (int plane = 0; plane < nplanes; ++plane) {
                size_t at = (((size_t)plane * height + y) * width + x) * 3;
                for (int color = 0; color < 3; ++color)
                    values[plane][color] += w * rgb[at + color];
            }
        }
    }
    double error = fabs(covered - expected);
    if (error > 1e-8 || covered <= 0.0) return 3;
    *maximum_error = fmax(*maximum_error, error);
    for (int plane = 0; plane < nplanes; ++plane)
        for (int color = 0; color < 3; ++color)
            values[plane][color] /= covered;
    return 0;
}

int e483_resample(
    const uint8_t *rgb, int width, int height, int nplanes,
    const double *origins, const double *step, int ntiles,
    uint8_t *destination, double *maximum_error
) {
    if (width <= 0 || height <= 0 || nplanes <= 0 || nplanes > MAX_PLANES || ntiles <= 0)
        return 4;
    const double ux = step[0], uy = step[1], vx = step[2], vy = step[3];
    double expected = fabs(ux * vy - uy * vx);
    if (!isfinite(expected) || expected <= 0.0) return 5;
    *maximum_error = 0.0;
    for (int tile = 0; tile < ntiles; ++tile) {
        for (int row = 0; row < SIDE; ++row) {
            for (int column = 0; column < SIDE; ++column) {
                double x = origins[2 * tile] + column * ux + row * vx;
                double y = origins[2 * tile + 1] + column * uy + row * vy;
                struct point cell[4] = {
                    {x, y}, {x + ux, y + uy},
                    {x + ux + vx, y + uy + vy}, {x + vx, y + vy}
                };
                double colors[MAX_PLANES][3] = {{0}};
                int status = integrate_cell(rgb, width, height, nplanes, cell, expected, colors, maximum_error);
                if (status) return status;
                for (int plane = 0; plane < nplanes; ++plane) {
                    size_t dst = ((((size_t)plane * ntiles + tile) * SIDE + row) * SIDE + column) * 3;
                    for (int color = 0; color < 3; ++color) {
                        double rounded = floor(colors[plane][color] + 0.5);
                        if (!isfinite(rounded) || rounded < 0.0 || rounded > 255.0) return 6;
                        destination[dst + color] = (uint8_t)rounded;
                    }
                }
            }
        }
    }
    return 0;
}

/* Sample an indexed 8-bit PNG row by row. Outputs original palette indices. */
#include <png.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    FILE *stream;
    unsigned x, y, width, height;
} Window;

typedef struct {
    double left, top, right, bottom;
    double area[5];
} FractionBox;

static unsigned semantic(png_color rgb) {
    if (rgb.red == 1 && rgb.green == 120 && rgb.blue == 1) return 1;
    if (rgb.red == 255 && rgb.green == 153 && rgb.blue == 128) return 2;
    if (rgb.red == 232 && rgb.green == 209 && rgb.blue == 187) return 3;
    if (rgb.red == 204 && rgb.green == 255 && rgb.blue == 204) return 4;
    return 0;
}

static void add_row(FractionBox *box, unsigned y, const unsigned char *row, const unsigned char *labels) {
    double height = fmin(y + 1, box->bottom) - fmax(y, box->top);
    if (height <= 0) return;
    unsigned left = (unsigned)floor(box->left), right = (unsigned)ceil(box->right);
    for (unsigned x = left; x < right; x++) {
        double width = fmin(x + 1, box->right) - fmax(x, box->left);
        box->area[labels[row[x]]] += width * height;
    }
}

static unsigned number(const char *text, unsigned limit) {
    char *end;
    unsigned long value = strtoul(text, &end, 10);
    if (*text == '\0' || *end != '\0' || value > limit) exit(3);
    return (unsigned)value;
}

int main(int argc, char **argv) {
    /* input png, palette rgb, resized index output, width, height, then
       zero or more groups of (indexed output, x, y, width, height). */
    int fractions = argc == 9 && strcmp(argv[6], "--fractions") == 0;
    if (!fractions && (argc < 6 || (argc - 6) % 5 || (argc - 6) / 5 > 64)) return 2;
    FILE *input = fopen(argv[1], "rb");
    FILE *palette_file = fopen(argv[2], "wb");
    FILE *sample = fopen(argv[3], "wb");
    if (!input || !palette_file || !sample) return 4;
    png_structp decoder = png_create_read_struct(PNG_LIBPNG_VER_STRING, NULL, NULL, NULL);
    if (!decoder) return 5;
    png_infop info = png_create_info_struct(decoder);
    if (!info || setjmp(png_jmpbuf(decoder))) return 5;
    png_set_user_limits(decoder, 65536, 65536);
    png_init_io(decoder, input);
    png_read_info(decoder, info);
    unsigned width = png_get_image_width(decoder, info), height = png_get_image_height(decoder, info);
    unsigned small_w = number(argv[4], width), small_h = number(argv[5], height);
    if (small_w == 0 || small_h == 0 || png_get_color_type(decoder, info) != PNG_COLOR_TYPE_PALETTE ||
        png_get_bit_depth(decoder, info) != 8 || png_get_interlace_type(decoder, info) != PNG_INTERLACE_NONE ||
        png_get_valid(decoder, info, PNG_INFO_tRNS)) return 6;
    png_colorp palette;
    int colors;
    if (!png_get_PLTE(decoder, info, &palette, &colors)) return 7;
    unsigned char labels[256] = {0};
    for (int i = 0; i < colors; i++) {
        unsigned char rgb[3] = {palette[i].red, palette[i].green, palette[i].blue};
        if (fwrite(rgb, 1, 3, palette_file) != 3) return 8;
        labels[i] = (unsigned char)semantic(palette[i]);
    }
    Window windows[64];
    int n = fractions ? 0 : (argc - 6) / 5;
    for (int i = 0; i < n; i++) {
        int j = 6 + 5*i;
        unsigned x = number(argv[j+1], width), y = number(argv[j+2], height);
        unsigned w = number(argv[j+3], width), h = number(argv[j+4], height);
        if (!w || !h || x + w > width || y + h > height) return 9;
        windows[i] = (Window){fopen(argv[j], "wb"), x, y, w, h};
        if (!windows[i].stream) return 4;
    }
    FractionBox *boxes = NULL;
    int box_count = 0;
    if (fractions) {
        FILE *specs = fopen(argv[7], "r");
        if (!specs || fscanf(specs, "%d", &box_count) != 1 || box_count < 1 || box_count > 5000) return 11;
        boxes = calloc((size_t)box_count, sizeof *boxes);
        if (!boxes) return 10;
        for (int i = 0; i < box_count; i++) {
            FractionBox *box = boxes + i;
            if (fscanf(specs, "%lf%lf%lf%lf", &box->left, &box->top, &box->right, &box->bottom) != 4 ||
                !(0 <= box->left && box->left < box->right && box->right <= width &&
                  0 <= box->top && box->top < box->bottom && box->bottom <= height)) return 11;
        }
        fclose(specs);
    }
    unsigned char *row = malloc(width), *indexed = malloc(small_w);
    if (!row || !indexed) return 10;
    unsigned target_y = 0;
    for (unsigned y = 0; y < height; y++) {
        png_read_row(decoder, row, NULL);
        if (target_y < small_h && y == (size_t)target_y * height / small_h) {
            for (unsigned x = 0; x < small_w; x++) indexed[x] = row[(size_t)x * width / small_w];
            if (fwrite(indexed, 1, small_w, sample) != small_w) return 8;
            target_y++;
        }
        for (int i = 0; i < n; i++) {
            Window frame = windows[i];
            if (frame.y <= y && y < frame.y + frame.height &&
                fwrite(row + frame.x, 1, frame.width, frame.stream) != frame.width) return 8;
        }
        for (int i = 0; i < box_count; i++) add_row(boxes + i, y, row, labels);
    }
    png_read_end(decoder, info);
    for (int i = 0; i < n; i++) if (fclose(windows[i].stream) != 0) return 8;
    if (fractions) {
        FILE *out = fopen(argv[8], "w");
        if (!out) return 4;
        for (int i = 0; i < box_count; i++) {
            FractionBox box = boxes[i];
            double total = (box.right - box.left) * (box.bottom - box.top);
            if (fprintf(out, "%.17g,%.17g,%.17g,%.17g,%.17g\n", box.area[0]/total,
                        box.area[1]/total, box.area[2]/total, box.area[3]/total, box.area[4]/total) < 0) return 8;
        }
        if (fclose(out) != 0) return 8;
        free(boxes);
    }
    if (fclose(sample) != 0 || fclose(palette_file) != 0) return 8;
    fclose(input);
    free(row);
    free(indexed);
    png_destroy_read_struct(&decoder, &info, NULL);
    return target_y == small_h ? 0 : 11;
}

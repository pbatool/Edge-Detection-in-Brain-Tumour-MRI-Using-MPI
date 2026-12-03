
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <mpi.h>


int main(int argc, char *argv[])
{
   
    int x, y, i, j;

    if (argc != 2) {
        printf("Usage: %s input.pgm\n", argv[0]);
        return 1;
    }

    const char *output_name = "sobel_output.pgm";
    FILE *in = fopen(argv[1], "rb");
    if (in == NULL) {
        perror("Could not open input image");
        return 1;
    }

    char format[3];
    int width, height, max_value;
    if (fscanf(in, "%2s%d%d%d", format, &width, &height, &max_value) != 4 ||
        strcmp(format, "P5") != 0 || max_value != 255) {
        fprintf(stderr, "Input must be an 8-bit binary PGM (P5) image.\n");
        fclose(in);
        return 1;
    }
    fgetc(in); 

    unsigned char *image = malloc((size_t)width * height);
    unsigned char *edges = calloc((size_t)width * height, 1);
    if (image == NULL || edges == NULL) {
        fprintf(stderr, "Not enough memory for the image.\n");
        fclose(in);
        free(image);
        free(edges);
        return 1;
    }

    size_t pixels = (size_t)width * height;
    if (fread(image, 1, pixels, in) != pixels) {
        fprintf(stderr, "Could not read all image pixels.\n");
        fclose(in);
        free(image);
        free(edges);
        return 1;
    }
    fclose(in);

    /* Sobel masks: measure brightness change horizontally and vertically. */
    const int sx[3][3] = {{-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1}};
    const int sy[3][3] = {{-1, -2, -1}, {0, 0, 0}, {1, 2, 1}};

   MPI_Init(&argc, &argv);
    double start = MPI_Wtime();

    for (y = 1; y < height - 1; y++) {
        for (x = 1; x < width - 1; x++) {
            int gx = 0, gy = 0;
            for (j = -1; j <= 1; j++) {
                for (i = -1; i <= 1; i++) {
                    int value = image[(size_t)(y + j) * width + (x + i)];
                    gx += value * sx[j + 1][i + 1];
                    gy += value * sy[j + 1][i + 1];
                }
            }
            int magnitude = (int)sqrt((double)gx * gx + (double)gy * gy);
            if (magnitude > 255) magnitude = 255;
            edges[(size_t)y * width + x] = (unsigned char)magnitude;
        }
    }


    double seconds = MPI_Wtime() - start;
    

    FILE *out = fopen(output_name, "wb");
    if (out == NULL) {
        perror("Could not open output image");
        free(image);
        free(edges);
        return 1;
    }
    fprintf(out, "P5\n%d %d\n255\n", width, height);
    fwrite(edges, 1, pixels, out);
    fclose(out);

    printf("Image size: %d x %d\n", width, height);
    printf("Serial Sobel processing time: %.6f seconds\n", seconds);
    printf("Edge image saved as: %s\n", output_name);

    free(image);
    free(edges);
    MPI_Finalize();
    return 0;
}





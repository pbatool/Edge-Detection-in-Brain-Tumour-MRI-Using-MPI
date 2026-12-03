/*
 * Uses row decomposition, MPI_Scatterv, MPI_Sendrecv, MPI_Gatherv.
 */
#include <mpi.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>

int main(int argc, char *argv[])
{
    int rank, p;
    int width = 0, height = 0, max_value;
    int *counts = NULL, *displs = NULL;
    int *row_counts = NULL;
    int local_rows, start_row;
    unsigned char *image = NULL, *result = NULL;
    unsigned char *local = NULL, *local_edges = NULL;
    size_t pixels;
    FILE *in = NULL, *out = NULL;
    char format[3];
    int r, y, x, j, i, gx, gy, value, magnitude;
    int up, down;
    double start, elapsed;
    const char *output_name = "sobel_mpi_output.pgm";

    const int sx[3][3] = {
        {-1, 0, 1},
        {-2, 0, 2},
        {-1, 0, 1}
    };
    const int sy[3][3] = {
        {-1, -2, -1},
        { 0,  0,  0},
        { 1,  2,  1}
    };

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);

    if (argc != 2) {
        if (rank == 0)
            fprintf(stderr, "Usage: %s input.pgm\n", argv[0]);
        MPI_Finalize();
        return 1;
    }

    /* Step 1: Only process 0 opens and reads the image */
    if (rank == 0) {
        in = fopen(argv[1], "rb");
        if (in == NULL) {
            perror("Could not open input image");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        if (fscanf(in, "%2s%d%d%d", format, &width, &height,
                   &max_value) != 4 ||
            strcmp(format, "P5") != 0 ||
            max_value != 255 ||
            width < 1 || height < 1 ||
            (long long)width * height > INT_MAX) {
            fprintf(stderr,
                    "Expected an 8-bit binary PGM (P5), "
                    "with width*height <= INT_MAX.\n");
            fclose(in);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

       
        if (fgetc(in) == EOF) {
            fprintf(stderr, "Incomplete PGM header.\n");
            fclose(in);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        pixels = (size_t)width * height;
        image = (unsigned char *)malloc(pixels);
        result = (unsigned char *)calloc(pixels, 1);

        if (image == NULL || result == NULL) {
            fprintf(stderr, "Not enough memory on process 0.\n");
            fclose(in);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        if (fread(image, 1, pixels, in) != pixels) {
            fprintf(stderr, "Could not read all image pixels.\n");
            fclose(in);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        fclose(in);
    }

    /* Step 2: Tell all processes the image dimensions */
    MPI_Bcast(&width, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&height, 1, MPI_INT, 0, MPI_COMM_WORLD);

    /*  every rank must own at least one row */
    if (p > height) {
        if (rank == 0)
            fprintf(stderr, "Number of processes must be <= image height.\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    row_counts = (int *)malloc((size_t)p * sizeof(int));
    counts = (int *)malloc((size_t)p * sizeof(int));
    displs = (int *)malloc((size_t)p * sizeof(int));
    if (row_counts == NULL || counts == NULL || displs == NULL) {
        fprintf(stderr, "Rank %d: allocation failed.\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    /* This Block distribution also works if height is not divisible by p */
    for (r = 0; r < p; r++) {
        int first = (int)((long long)r * height / p);
        int after = (int)((long long)(r + 1) * height / p);
        row_counts[r] = after - first;
        counts[r] = row_counts[r] * width;
        displs[r] = first * width;
    }
    local_rows = row_counts[rank];
    start_row = displs[rank] / width;

    /* Two extra full rows: top halo at 0, bottom halo at local_rows+1 */
    local = (unsigned char *)calloc(
        (size_t)(local_rows + 2) * width, 1);
    local_edges = (unsigned char *)calloc(
        (size_t)local_rows * width, 1);

    if (local == NULL || local_edges == NULL) {
        fprintf(stderr, "Rank %d: local allocation failed.\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    start = MPI_Wtime();

    /* Step 3: Scatter image rows. Local real rows begin at local + width */
    MPI_Scatterv(image, counts, displs, MPI_UNSIGNED_CHAR,
                 local + width, local_rows * width,
                 MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);

    up = (rank == 0) ? MPI_PROC_NULL : rank - 1;
    down = (rank == p - 1) ? MPI_PROC_NULL : rank + 1;

    /* Step 4: Exchange halo rows with neighboring processes.
       Round 1: send first real row upward, receive bottom halo from below */
    MPI_Sendrecv(local + width, width, MPI_UNSIGNED_CHAR,
                 up, 10,
                 local + (size_t)(local_rows + 1) * width,
                 width, MPI_UNSIGNED_CHAR, down, 10,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);

    /* Round 2: send last real row downward, receive top halo from above */
    MPI_Sendrecv(local + (size_t)local_rows * width,
                 width, MPI_UNSIGNED_CHAR, down, 20,
                 local, width, MPI_UNSIGNED_CHAR, up, 20,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);

    /* Step 5: Using Sobel filter as in serial code */
    for (y = 0; y < local_rows; y++) {
        int global_y = start_row + y;

        /* Border output pixels stay zero, as in serial code also */
        if (global_y == 0 || global_y == height - 1)
            continue;

        for (x = 1; x < width - 1; x++) {
            gx = 0;
            gy = 0;

            for (j = -1; j <= 1; j++) {
                for (i = -1; i <= 1; i++) {
                    value = local[(size_t)(y + 1 + j) * width
                                  + (x + i)];
                    gx += value * sx[j + 1][i + 1];
                    gy += value * sy[j + 1][i + 1];
                }
            }

            magnitude = (int)sqrt((double)gx * gx +
                                  (double)gy * gy);
            if (magnitude > 255)
                magnitude = 255;

            local_edges[(size_t)y * width + x] =
                (unsigned char)magnitude;
        }
    }

    /* Step 6: Gather processed rows into process 0's image */
    MPI_Gatherv(local_edges, local_rows * width, MPI_UNSIGNED_CHAR,
                result, counts, displs, MPI_UNSIGNED_CHAR,
                0, MPI_COMM_WORLD);

    /* Step 7: Measure elapsed parallel computation time */
    MPI_Barrier(MPI_COMM_WORLD);
    elapsed = MPI_Wtime() - start;

    /* Step 8: Save the complete image on process 0 only */
    if (rank == 0) {
        out = fopen(output_name, "wb");
        if (out == NULL) {
            perror("Could not create output image");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        fprintf(out, "P5\n%d %d\n255\n", width, height);
        if (fwrite(result, 1, (size_t)width * height, out) !=
            (size_t)width * height) {
            fprintf(stderr, "Error writing output image.\n");
            fclose(out);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        fclose(out);

        printf("Image size: %d x %d\n", width, height);
        printf("MPI processes: %d\n", p);
        printf("Parallel Sobel time: %.6f seconds\n", elapsed);
        printf("Output saved as: %s\n", output_name);
    }

    free(image);
    free(result);
    free(local);
    free(local_edges);
    free(row_counts);
    free(counts);
    free(displs);

    MPI_Finalize();
    return 0;
}

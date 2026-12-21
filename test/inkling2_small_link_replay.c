// SPDX-License-Identifier: Apache-2.0
// Isolated Linux dual-GPU replay. Feed one line per nonempty layer:
// step layer gpu0_misses gpu1_misses [gpu0_pin_mask gpu1_pin_mask].
// --halves sends half of each missed bank to each device. Output counts are half banks.
// --mixed compares staging with selected pinned banks. No provisioning in timers.
// --continuous NV0 NV1 MX1 removes layer barriers for the measured format mix.
// --write-through NV0 NV1 MX1 compares ring uploads to retained misses.
// --owners reads layer and two policy bits per upload, in each stage's
// original order. Compare staged, bit 0 pinned and bit 1 pinned.
// Build with -DIFN_LINK_NT -mavx2 for --retained. Bit 1 marks hits.
// Compare ring, free retention on misses, and NT writes on misses.
#include "../experimental/small/host/inkling2_small_decode_stage.c"
#include <stdio.h>
#include <time.h>

enum { IFN_POOL = 512 << 20, IFN_MAX_BANK = 32 << 20, IFN_MAX_VISITS = 48 * 512 };

typedef struct {
    unsigned step, layer, count[2], mask[2];
} ifn_visit;

typedef struct {
    ifn_stage *stage;
    unsigned char *source, *pinned;
    void *target[8];
    size_t cursor;
    int device, mixed, retain, halves;
    unsigned nv, mx;
} ifn_link;

static ifn_visit ifn_visits[IFN_MAX_VISITS];
static unsigned ifn_count;
static pthread_barrier_t ifn_gate;
static unsigned char ifn_layers[2][8 * IFN_MAX_VISITS];
static unsigned char ifn_policies[2][8 * IFN_MAX_VISITS];
static unsigned ifn_lengths[2];

static void ifn_require(int ok) {
    if (!ok) {
        fprintf(stderr, "link replay failed\n");
        exit(1);
    }
}

static void ifn_check(int status) {
    if (status) {
        fprintf(stderr, "CUDA failure %d\n", status);
        exit(1);
    }
}

static unsigned long long ifn_time(void) {
    struct timespec now;
    ifn_require(clock_gettime(CLOCK_MONOTONIC, &now) == 0);
    return (unsigned long long)now.tv_sec * 1000000000 + now.tv_nsec;
}

static void ifn_transfer(ifn_link *link, unsigned layer, int slot, int mode, int verify) {
    size_t n = 4608 * 2304;
    size_t banks[2][4] = {{n, n / 8, n / 2, n / 16}, {2 * n, n / 16, n, n / 32}};
    size_t *sizes = banks[layer >= 40];
    if (link->halves)
        for (int i = 0; i < 4; ++i)
            sizes[i] /= 2;
    size_t total = sizes[0] + sizes[1] + sizes[2] + sizes[3];
    ifn_require(total <= IFN_MAX_BANK);
    if (link->cursor + total > IFN_POOL)
        link->cursor = 0;
    unsigned char *saved = link->pinned + link->cursor;
    unsigned char *src = mode && mode < 3 ? saved : link->source + link->cursor;
    link->cursor += total;
    int d = link->device;
    unsigned char *dst = link->target[slot];
#ifdef IFN_LINK_NT
    // Owner sets the policy before publishing the next worker epoch.
    link->stage->streaming = mode == 4;
#endif
    if (mode >= 3) {
        // Each stream has a private pool. The previous call drained it.
        // No chunk is overwritten within a bank, even on a pool wrap.
        ifn_ring *ring = &link->stage->gpu[d];
        ifn_check(cudaSetDevice(d));
        size_t offset = 0;
        int slot = 0;
        for (int i = 0; i < 4; ++i) {
            for (size_t left = sizes[i]; left;) {
                size_t len = left > IFN_CHUNK ? IFN_CHUNK : left;
                if (mode == 3)
                    ifn_check(cudaEventSynchronize(ring->ready[slot]));
                ifn_copy_chunk(link->stage, saved + offset, src + offset, len);
                ifn_check(cudaMemcpyAsync(dst + offset, saved + offset, len, cudaMemcpyHostToDevice, ring->stream));
                if (mode == 3)
                    ifn_check(cudaEventRecord(ring->ready[slot], ring->stream));
                slot = (slot + 1) % IFN_SLOTS;
                offset += len;
                left -= len;
            }
        }
        ifn_check(cudaStreamSynchronize(ring->stream));
        if (verify)
            ifn_require(memcmp(saved, src, total) == 0);
    } else if (!mode) {
        const void *parts[4] = {src, src + sizes[0], src + sizes[0] + sizes[1], src + total - sizes[3]};
        ifn_check(ifn_stage_upload(link->stage, d, total, parts, sizes, &link->target[slot]));
    } else {
        ifn_ring *ring = &link->stage->gpu[d];
        ifn_check(cudaSetDevice(d));
        size_t offset = 0;
        int j = 0;
        for (int i = 0; i < 4; ++i) {
            for (size_t left = sizes[i]; left;) {
                size_t len = mode == 1 && left > IFN_CHUNK ? IFN_CHUNK : left;
                if (mode == 1)
                    ifn_check(cudaEventSynchronize(ring->ready[j]));
                ifn_check(cudaMemcpyAsync(dst + offset, src + offset, len, cudaMemcpyHostToDevice, ring->stream));
                if (mode == 1)
                    ifn_check(cudaEventRecord(ring->ready[j], ring->stream));
                j = (j + 1) % IFN_SLOTS;
                offset += len;
                left -= len;
            }
        }
        ifn_check(cudaStreamSynchronize(ring->stream));
    }
    if (verify) {
        unsigned char *back = malloc(total);
        ifn_require(back != NULL);
        ifn_check(cudaMemcpy(back, dst, total, cudaMemcpyDeviceToHost));
        ifn_require(memcmp(back, src, total) == 0);
        free(back);
    }
}

static void ifn_owners(ifn_link *link, int round, int arm) {
    int d = link->device;
    unsigned bit = (1u << arm) >> 1;
    pthread_barrier_wait(&ifn_gate);
    unsigned long long start = ifn_time();
    for (unsigned i = 0; i < ifn_lengths[d]; ++i) {
        int mode = (ifn_policies[d][i] & bit) ? 2 : 0;
        if (link->retain && arm)
            mode = (ifn_policies[d][i] & 2) ? 2 : (arm == 2 ? 4 : 0);
        ifn_transfer(link, ifn_layers[d][i], (int)(i % 8), mode, 0);
    }
    unsigned long long end = ifn_time();
    printf("%d %d %d %llu %llu\n", round, arm, d, start, end);
}

static void ifn_continuous(ifn_link *link, int round, int mode) {
    unsigned total = link->nv + link->mx;
    unsigned mx = 0;
    pthread_barrier_wait(&ifn_gate);
    unsigned long long start = ifn_time();
    for (unsigned i = 0; i < total; ++i) {
        // Spread the less frequent format throughout the whole transfer.
        unsigned next = (i + 1) * link->mx / total;
        ifn_transfer(link, next > mx ? 40 : 0, (int)(i % 8), mode, 0);
        mx = next;
    }
    unsigned long long end = ifn_time();
    ifn_require(mx == link->mx);
    printf("%d %d %d %llu %llu\n", round, mode, link->device, start, end);
}

static void *ifn_run(void *arg) {
    ifn_link *link = arg;
    int d = link->device;
    ifn_check(cudaSetDevice(d));
    ifn_check(cudaHostAlloc((void **)&link->pinned, IFN_POOL, cudaHostAllocPortable));
    link->source = malloc(IFN_POOL);
    ifn_require(link->source != NULL);
    for (size_t i = 0; i < IFN_POOL; ++i)
        link->source[i] = (unsigned char)(i ^ (i >> 11) ^ (i >> 23) ^ d);
    memcpy(link->pinned, link->source, IFN_POOL);
    for (int j = 0; j < 8; ++j)
        ifn_check(cudaMalloc(&link->target[j], IFN_MAX_BANK));
    for (int mode = 0; mode < 3; ++mode)
        for (int j = 0; j < 8; ++j)
            ifn_transfer(link, j % 2 ? 40 : 0, j, mode, 1);
    if (link->retain) {
        link->cursor = IFN_POOL - IFN_MAX_BANK;
        for (int mode = 3; mode <= 4; ++mode) {
            memset(link->pinned, 0, IFN_POOL);
            for (int j = 0; j < 32; ++j)
                ifn_transfer(link, j % 2 ? 40 : 0, j % 8, mode, 1);
        }
    }
    for (int round = 0; round < 4; ++round) {
        int arms = link->mixed || (link->nv && !link->retain) ? 2 : 3;
        for (int arm = 0; arm < arms; ++arm) {
            int mode = round % 2 ? arms - 1 - arm : arm;
            link->cursor = 0;
            if (ifn_lengths[d]) {
                ifn_owners(link, round, mode);
                continue;
            }
            if (link->nv) {
                ifn_continuous(link, round, link->retain && mode ? mode + 2 : 2 * mode);
                continue;
            }
            for (unsigned i = 0; i < ifn_count; ++i) {
                ifn_visit v = ifn_visits[i];
                if (link->halves) {
                    unsigned halves = v.count[0] + v.count[1];
                    v.count[0] = v.count[1] = halves;
                }
                pthread_barrier_wait(&ifn_gate);
                unsigned long long start = ifn_time();
                for (unsigned j = 0; j < v.count[d]; ++j) {
                    int policy = mode;
                    if (link->mixed && mode)
                        policy = (v.mask[d] & (1u << j)) ? 2 : 0;
                    ifn_transfer(link, v.layer, (int)j, policy, 0);
                }
                unsigned long long end = ifn_time();
                printf("%d %d %u %u %u %u %d %llu %llu\n", round, mode, v.step, v.layer,
                       v.count[0], v.count[1], d, start, end);
            }
        }
    }
    pthread_barrier_wait(&ifn_gate);
    for (int j = 0; j < 8; ++j)
        ifn_check(cudaFree(link->target[j]));
    ifn_check(cudaFreeHost(link->pinned));
    free(link->source);
    return NULL;
}

static void ifn_schedule(int mixed) {
    ifn_visit v = {0};
    char line[80], extra;
    while (fgets(line, sizeof(line), stdin)) {
        if (mixed)
            ifn_require(sscanf(line, "%5u %5u %5u %5u %5u %5u %c", &v.step, &v.layer,
                               &v.count[0], &v.count[1], &v.mask[0], &v.mask[1], &extra) == 6);
        else
            ifn_require(sscanf(line, "%5u %5u %5u %5u %c", &v.step, &v.layer,
                               &v.count[0], &v.count[1], &extra) == 4);
        ifn_require(ifn_count < IFN_MAX_VISITS && v.step < 512 && v.layer < 48 &&
                    v.count[0] <= 8 && v.count[1] <= 8 && v.count[0] + v.count[1] > 0 &&
                    v.count[0] + v.count[1] <= 8 &&
                    v.mask[0] < (1u << v.count[0]) && v.mask[1] < (1u << v.count[1]));
        if (ifn_count) {
            ifn_visit prev = ifn_visits[ifn_count - 1];
            ifn_require(prev.step < v.step || (prev.step == v.step && prev.layer < v.layer));
        }
        ifn_visits[ifn_count++] = v;
    }
    ifn_require(feof(stdin) && !ferror(stdin) && ifn_count);
}

int main(int argc, char **argv) {
    int halves = argc == 2 && !strcmp(argv[1], "--halves");
    int mixed = argc == 2 && !strcmp(argv[1], "--mixed");
    int retain = argc == 5 && !strcmp(argv[1], "--write-through");
    int continuous = retain || (argc == 5 && !strcmp(argv[1], "--continuous"));
    int owners = argc == 2 && !strcmp(argv[1], "--owners");
#ifdef IFN_LINK_NT
    if (argc == 2 && !strcmp(argv[1], "--retained"))
        owners = retain = 1;
#endif
    ifn_require(argc == 1 || halves || mixed || continuous || owners);
    ifn_link links[2] = {{0}};
    if (owners) {
        unsigned layer, mask;
        char line[80], extra;
        while (fgets(line, sizeof(line), stdin)) {
            ifn_require(sscanf(line, "%5u %5u %c", &layer, &mask, &extra) == 2 && layer < 48 && mask < 4);
            unsigned d = layer / 24;
            unsigned i = ifn_lengths[d]++;
            ifn_require(i < sizeof(ifn_layers[d]));
            ifn_layers[d][i] = (unsigned char)layer;
            ifn_policies[d][i] = (unsigned char)mask;
        }
        ifn_require(feof(stdin) && !ferror(stdin) && ifn_lengths[0] && ifn_lengths[1]);
    } else if (continuous) {
        unsigned counts[3];
        for (int i = 0; i < 3; ++i) {
            char *end;
            long n = strtol(argv[i + 2], &end, 10);
            ifn_require(!*end && n > 0 && n <= 20000);
            counts[i] = (unsigned)n;
        }
        links[0].nv = counts[0];
        links[1].nv = counts[1];
        links[1].mx = counts[2];
    } else {
        ifn_schedule(mixed);
    }
    int devices;
    ifn_check(cudaGetDeviceCount(&devices));
    ifn_require(devices == 2);
    int cpus[2][7] = {{4, 12, 28, 36, 44, 52, 60}, {5, 13, 29, 37, 45, 53, 61}};
    ifn_require(!pthread_barrier_init(&ifn_gate, NULL, 2));
    for (int d = 0; d < 2; ++d) {
        links[d].device = d;
        links[d].halves = halves;
        links[d].mixed = mixed;
        links[d].retain = retain;
        ifn_require(!ifn_stage_open(&links[d].stage, cpus[d]));
    }
    pthread_t other;
    ifn_require(!pthread_create(&other, NULL, ifn_run, &links[1]));
    ifn_run(&links[0]);
    ifn_require(!pthread_join(other, NULL));
    for (int d = 0; d < 2; ++d)
        ifn_require(!ifn_stage_close(links[d].stage));
    ifn_require(!pthread_barrier_destroy(&ifn_gate));
    return fflush(stdout) || ferror(stdout);
}

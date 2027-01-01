/*
The sampling loop of heuristic.beat_chance in C, because Python spends nearly all of the heuristic's
time in it. It does the same thing step by step and draws the same random numbers, so the estimate
and the state of the random generator afterwards are identical (tests/test_fast_beat_chance.py).

Python's random module is a Mersenne Twister (MT19937, Matsumoto and Nishimura 1998). next_word is
its standard output step; random_below and the shuffle follow random.Random.
*/
#include <stdint.h>

#define STATE_WORDS 624
#define STATE_SHIFT 397
#define NUM_RANKS 13

/* Makes the next 624 words from the last ones, once all of those have been used. */
static void refill(uint32_t *state) {
    int next_index = 1;
    int shifted_index = STATE_SHIFT;
    for (int i = 0; i < STATE_WORDS; i++) {
        uint32_t mixed = (state[i] & 0x80000000u) | (state[next_index] & 0x7fffffffu);
        /* The constant is mixed in only when the last bit is 1: 0 - 1 has every bit set. */
        uint32_t constant = (0u - (mixed & 1u)) & 0x9908b0dfu;
        state[i] = state[shifted_index] ^ (mixed >> 1) ^ constant;
        /* Both indexes wrap round to 0 after the last word. */
        next_index++;
        if (next_index == STATE_WORDS) {
            next_index = 0;
        }
        shifted_index++;
        if (shifted_index == STATE_WORDS) {
            shifted_index = 0;
        }
    }
}

/* The next 32 random bits. state holds STATE_WORDS words, then the position of the next one. */
static inline uint32_t next_word(uint32_t *state) {
    uint32_t position = state[STATE_WORDS];
    if (position >= STATE_WORDS) {
        refill(state);
        position = 0;
    }
    uint32_t word = state[position];
    state[STATE_WORDS] = position + 1;
    word ^= word >> 11;
    word ^= (word << 7) & 0x9d2c5680u;
    word ^= (word << 15) & 0xefc60000u;
    word ^= word >> 18;
    return word;
}

/* A random whole number from 0 to limit - 1: draw just enough bits, again while it is too large. */
static int random_below(uint32_t *state, int limit) {
    /* The zeros in front of limit's highest bit: shifting them away leaves just enough bits. */
    int unused_bits = __builtin_clz((unsigned int)limit);
    int drawn = (int)(next_word(state) >> unused_bits);
    while (drawn >= limit) {
        drawn = (int)(next_word(state) >> unused_bits);
    }
    return drawn;
}

/*
heuristic.beatable for one sampled hand. The caller has ruled out bombs.
hand: card numbers; ranks[card] is a card's rank and above_top[card] is 1 if it is higher than the
play's top card. The play is num_ranks ranks in a row with group_size cards each, up to top_rank.
*/
static int hand_beats(const int *hand, int hand_size, const int *ranks, const int *above_top,
                      int group_size, int num_ranks, int top_rank) {
    if (group_size * num_ranks > hand_size) {
        return 0;
    }
    int counts[NUM_RANKS] = {0};
    int higher_card_of_top_rank = 0;
    for (int i = 0; i < hand_size; i++) {
        int card = hand[i];
        counts[ranks[card]]++;
        if (ranks[card] == top_rank && above_top[card]) {
            higher_card_of_top_rank = 1;
        }
    }
    for (int rank = top_rank; rank < NUM_RANKS; rank++) {
        int first_rank = rank - num_ranks + 1;
        if (first_rank < 0) {
            continue;
        }
        int filled = 1;
        for (int window_rank = first_rank; window_rank <= rank; window_rank++) {
            if (counts[window_rank] < group_size) {
                filled = 0;
            }
        }
        if (filled && (rank > top_rank || higher_card_of_top_rank)) {
            return 1;
        }
    }
    return 0;
}

/*
How many of `samples` random deals give some opponent a hand that beats the play.
state: the random generator's 625 words, changed in place. pool: the unseen cards' numbers in
order, changed in place: as in Python, each deal shuffles the pool the last one left.
*/
int deals_with_beater(uint32_t *state, int *pool, int pool_size, const int *ranks,
                      const int *above_top, const int *opponent_sizes, int num_opponents,
                      int group_size, int num_ranks, int top_rank, int samples) {
    int deals = 0;
    for (int sample = 0; sample < samples; sample++) {
        for (int i = pool_size - 1; i > 0; i--) {
            int j = random_below(state, i + 1);
            int moved = pool[i];
            pool[i] = pool[j];
            pool[j] = moved;
        }
        int start = 0;
        for (int opponent = 0; opponent < num_opponents; opponent++) {
            /* A Python slice stops at the end of the list, so a hand can be cut short there. */
            int size = opponent_sizes[opponent];
            int available = pool_size - start;
            if (available < 0) {
                available = 0;
            }
            if (available > size) {
                available = size;
            }
            if (group_size * num_ranks <= size &&
                hand_beats(pool + start, available, ranks, above_top, group_size, num_ranks,
                           top_rank)) {
                deals++;
                break;
            }
            start += size;
        }
    }
    return deals;
}

static const iree_hal_dim_t S0_0[] = {1, 12, 4, 64};
static const iree_hal_dim_t S0_1[] = {1, 12, 1024, 64};
static const iree_hal_dim_t S0_3[] = {1, 1, 4, 1024};
static const kcase_t CASES[] = {
  {"sdpa_q4", "module.main", 4, {{1ull, 4, S0_0, IREE_HAL_ELEMENT_TYPE_FLOAT_32}, {2ull, 4, S0_1, IREE_HAL_ELEMENT_TYPE_FLOAT_32}, {3ull, 4, S0_1, IREE_HAL_ELEMENT_TYPE_FLOAT_32}, {4ull, 4, S0_3, IREE_HAL_ELEMENT_TYPE_FLOAT_32}}, 1, 1, {0}, 0},
};
#define NCASES 1

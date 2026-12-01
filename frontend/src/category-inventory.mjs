/** Race-safe state for the active runtime's verified category inventory. */
export function validateCategoryInventory(value) {
  if (!Array.isArray(value) || value.some(category => typeof category !== "string" || !category.trim())) {
    throw new Error("The categories response is invalid.");
  }
  if (new Set(value).size !== value.length) throw new Error("The categories response contains duplicates.");
  return [...value];
}

export function createCategoryInventory({ getCategories, getHealth, onChange = () => {} }) {
  const state = { status: "loading", categories: [], modelId: null, error: null };
  let generation = 0;
  const publish = () => onChange({ ...state, categories: [...state.categories] });
  const unavailable = (message) => {
    state.status = "unavailable";
    state.categories = [];
    state.error = message || "The active category inventory is unavailable.";
    state.modelId = null;
    publish();
    return { ...state, categories: [...state.categories] };
  };

  async function refresh() {
    const requestId = ++generation;
    const previousModelId = state.modelId;
    state.status = "loading";
    state.categories = [];
    state.error = null;
    publish();

    const healthBeforePromise = Promise.resolve().then(getHealth).catch(() => null);
    let categoryResponse;
    try { categoryResponse = await getCategories(); }
    catch (error) {
      if (requestId !== generation) return { ...state, categories: [...state.categories], stale: true };
      return unavailable("The active category inventory could not be loaded. Check the backend and retry.");
    }
    const healthBefore = await healthBeforePromise;
    const healthAfter = await Promise.resolve().then(getHealth).catch(() => null);
    if (requestId !== generation) return { ...state, categories: [...state.categories], stale: true };

    let categories;
    try { categories = validateCategoryInventory(categoryResponse?.categories); }
    catch { return unavailable("The backend returned an invalid category inventory."); }

    const beforeId = healthBefore?.ai?.model_id || null;
    const afterId = healthAfter?.ai?.model_id || null;
    if (beforeId && afterId && beforeId !== afterId) {
      return unavailable("The active model changed while categories were loading. Retry to refresh its inventory.");
    }
    if (healthAfter && healthAfter.ai?.ready !== true) {
      return unavailable("The decision runtime is not ready; categories cannot authorize inspection.");
    }
    if (healthAfter?.ai?.categories && JSON.stringify(healthAfter.ai.categories) !== JSON.stringify(categories)) {
      return unavailable("The health and category responses do not describe the same active inventory.");
    }
    if (healthAfter?.ai?.category_count != null && healthAfter.ai.category_count !== categories.length) {
      return unavailable("The active category count does not match the verified inventory.");
    }
    if (previousModelId && afterId && previousModelId !== afterId && beforeId && beforeId !== afterId) {
      return unavailable("The active model changed; retry category loading before using its inventory.");
    }

    state.categories = categories;
    state.modelId = afterId || beforeId || null;
    state.status = categories.length ? "ready" : "empty";
    state.error = null;
    publish();
    return { ...state, categories: [...state.categories] };
  }

  return { state, refresh };
}

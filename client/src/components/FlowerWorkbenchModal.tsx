import { useEffect, useMemo, useState } from 'react';
import { createPortal } from 'react-dom';
import { useTranslation } from 'react-i18next';
import clsx from 'clsx';
import {
  AlertTriangle,
  ArrowRight,
  Ban,
  BarChart3,
  BookOpen,
  Check,
  Droplets,
  Eraser,
  Flower2,
  Grid3X3,
  Info,
  Maximize2,
  RotateCcw,
  SlidersHorizontal,
  Sparkles,
  Trash2,
  Wand2,
  X,
} from 'lucide-react';
import {
  COLOR_SWATCHES,
  FLOWER_CATEGORIES,
  FLOWER_FAMILIES,
  WATER_BONUS_INFO,
  buildBreedingTree,
  computeEffectiveBreedingRate,
  estimateYieldDistribution,
  evaluateGarden,
  flowerKey,
  getAllBaseFlowerKeys,
  getColorName,
  getFamilyColorTiers,
  getFamilyName,
  getFamilyRecipes,
  getFlowerCategoryLabel,
  getFlowerDisplayName,
  getNextUnlockableRecipes,
  getRecipeByproductColors,
  getWaterBonusPct,
  solveOptimalFlowerLayout,
  type BoundaryMode,
  type BreedingTreeNode,
  type FlowerCategoryId,
  type FlowerColorId,
  type FlowerFamilyId,
  type FlowerPlantCell,
  type FlowerRecipe,
  type QuantityMode,
  type SolveObjective,
  type SpaceMode,
} from '@/utils/flowerHybrid';

const OWNED_STORAGE_KEY = 'maapetit-flower-owned-v1';
const GARDEN_SIZE_PRESETS = [
  { rows: 5, cols: 5, label: '5×5' },
  { rows: 7, cols: 7, label: '7×7' },
  { rows: 9, cols: 9, label: '9×9' },
] as const;

type WorkbenchTab = 'recipes' | 'simulator' | 'collection';
type CustomTool = 'obstacle' | 'plant';

interface FlowerWorkbenchModalProps {
  open: boolean;
  onClose: () => void;
  initialTarget?: { family: FlowerFamilyId; color: FlowerColorId } | null;
}

function loadOwnedSet(): Set<string> {
  try {
    const raw = localStorage.getItem(OWNED_STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed)) {
        return new Set(parsed.filter((item): item is string => typeof item === 'string'));
      }
    }
  } catch {
    // 忽略损坏的本地存储
  }
  return new Set(getAllBaseFlowerKeys());
}

function ColorChip({
  family,
  color,
  size = 'md',
  showFamily = false,
}: {
  family: FlowerFamilyId;
  color: FlowerColorId;
  size?: 'sm' | 'md';
  showFamily?: boolean;
}) {
  const sw = COLOR_SWATCHES[color];
  const label = showFamily ? getFlowerDisplayName(family, color) : getColorName(family, color);
  return (
    <span
      className={clsx(
        'inline-flex items-center gap-1.5 rounded-full border border-black/15 font-semibold whitespace-nowrap shadow-xs',
        size === 'sm' ? 'px-2.5 py-0.5 text-xs' : 'px-3 py-1 text-sm',
      )}
      style={{
        background: sw.accent
          ? `linear-gradient(135deg, ${sw.bg} 55%, ${sw.accent} 100%)`
          : sw.bg,
        color: sw.fg,
      }}
    >
      {label}
    </span>
  );
}

function BreedingTreeView({
  node,
  owned,
  onSimulateRecipe,
  depth = 0,
}: {
  node: BreedingTreeNode;
  owned: ReadonlySet<string>;
  onSimulateRecipe: (recipe: FlowerRecipe) => void;
  depth?: number;
}) {
  const { t } = useTranslation();
  const isOwned = owned.has(flowerKey(node.family, node.color));
  return (
    <div className={clsx('space-y-2.5', depth > 0 && 'ml-4 pl-4 border-l-2 border-accent/25')}>
      <div className="flex flex-wrap items-center gap-2">
        <ColorChip
          family={node.family}
          color={node.color}
          size={depth === 0 ? 'md' : 'sm'}
          showFamily={depth === 0}
        />
        <span className="rounded-md bg-bg-tertiary px-2 py-0.5 text-xs font-medium text-text-secondary">
          {node.isBase ? t('flowerWorkbench.baseSeed') : t('flowerWorkbench.hybridColor')}
        </span>
        {isOwned && (
          <span className="inline-flex items-center gap-1 rounded-md bg-success/15 px-2 py-0.5 text-xs font-semibold text-success">
            <Check className="h-3.5 w-3.5" />
            {t('flowerWorkbench.owned')}
          </span>
        )}
      </div>
      {node.recipes.map(({ recipe, parentA, parentB }) => (
        <div
          key={recipe.id}
          className="rounded-xl border border-border/80 bg-bg-secondary/75 p-3.5 space-y-3"
        >
          <div className="flex flex-wrap items-center justify-between gap-2.5">
            <div className="flex flex-wrap items-center gap-2 text-sm">
              <ColorChip family={recipe.family} color={recipe.parentA} size="sm" />
              <span className="text-text-muted font-bold">+</span>
              <ColorChip family={recipe.family} color={recipe.parentB} size="sm" />
              <ArrowRight className="h-4 w-4 text-text-muted" />
              <ColorChip family={recipe.family} color={recipe.result} size="sm" />
            </div>
            <button
              type="button"
              onClick={() => onSimulateRecipe(recipe)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-accent/45 bg-accent/12 px-3 py-1.5 text-xs font-semibold text-accent hover:bg-accent/20 transition-colors"
            >
              <Wand2 className="h-3.5 w-3.5" />
              {t('flowerWorkbench.oneClickLayout')}
            </button>
          </div>
          {(!parentA.isBase || !parentB.isBase) && (
            <div className="space-y-2.5 pt-1">
              {!parentA.isBase && (
                <BreedingTreeView
                  node={parentA}
                  owned={owned}
                  onSimulateRecipe={onSimulateRecipe}
                  depth={depth + 1}
                />
              )}
              {!parentB.isBase && parentB.color !== parentA.color && (
                <BreedingTreeView
                  node={parentB}
                  owned={owned}
                  onSimulateRecipe={onSimulateRecipe}
                  depth={depth + 1}
                />
              )}
            </div>
          )}
        </div>
      ))}
    </div>
  );
}

export function FlowerWorkbenchModal({
  open,
  onClose,
  initialTarget = null,
}: FlowerWorkbenchModalProps) {
  const { t } = useTranslation();
  const [tab, setTab] = useState<WorkbenchTab>('recipes');
  const [category, setCategory] = useState<FlowerCategoryId | 'all'>('all');
  const [collectionCategory, setCollectionCategory] = useState<FlowerCategoryId | 'all'>('all');
  const [selectedFamily, setSelectedFamily] = useState<FlowerFamilyId>('moon_rose');
  const [selectedTargetColor, setSelectedTargetColor] = useState<FlowerColorId>('black_velvet');

  useEffect(() => {
    if (open && initialTarget) {
      setCategory('all');
      setSelectedFamily(initialTarget.family);
      setSelectedTargetColor(initialTarget.color);
      setTab('recipes');
    }
  }, [open, initialTarget]);

  // 收集进度（本地持久化）
  const [owned, setOwned] = useState<Set<string>>(() => loadOwnedSet());

  // 双约束排阵求解器状态（默认：不限空间 + 数量约束基准）
  const [spaceMode, setSpaceMode] = useState<SpaceMode>('unbounded');
  const [customRows, setCustomRows] = useState(7);
  const [customCols, setCustomCols] = useState(7);
  const [customObstacles, setCustomObstacles] = useState<boolean[]>(() =>
    new Array<boolean>(49).fill(false),
  );
  const [boundaryMode, setBoundaryMode] = useState<BoundaryMode>('open_grass');
  const [customTool, setCustomTool] = useState<CustomTool>('obstacle');

  const [simFamily, setSimFamily] = useState<FlowerFamilyId>('moon_rose');
  const [activeRecipeId, setActiveRecipeId] = useState<string>(
    () => getFamilyRecipes('moon_rose')[0]?.id ?? '',
  );
  const [quantityMode, setQuantityMode] = useState<QuantityMode>('fixed_pair');
  const [countA, setCountA] = useState(4);
  const [countB, setCountB] = useState(4);
  const [totalCount, setTotalCount] = useState(10);
  const [strictNoByproduct, setStrictNoByproduct] = useState(false);
  const [objective, setObjective] = useState<SolveObjective>('max_judgments');

  // 浇水加成与期望概率参考参数
  const [guestWaterCount, setGuestWaterCount] = useState(0);
  const [npcWaterCount, setNpcWaterCount] = useState(0);
  const [baseRatePct, setBaseRatePct] = useState(8);

  // 自定义地形下手动微调覆盖层（null 表示展示实时自动求解结果）
  const [brushColor, setBrushColor] = useState<FlowerColorId | null>('pink');
  const [manualCells, setManualCells] = useState<Array<FlowerPlantCell | null> | null>(null);
  const [isPainting, setIsPainting] = useState(false);

  useEffect(() => {
    try {
      localStorage.setItem(OWNED_STORAGE_KEY, JSON.stringify(Array.from(owned)));
    } catch {
      // 忽略存储限制
    }
  }, [owned]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    const onMouseUp = () => setIsPainting(false);
    document.addEventListener('keydown', onKeyDown);
    window.addEventListener('mouseup', onMouseUp);
    return () => {
      document.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('mouseup', onMouseUp);
    };
  }, [open, onClose]);

  const filteredFamilies = useMemo(
    () =>
      category === 'all'
        ? FLOWER_FAMILIES
        : FLOWER_FAMILIES.filter((f) => f.category === category),
    [category],
  );

  const collectionFamilies = useMemo(
    () =>
      collectionCategory === 'all'
        ? FLOWER_FAMILIES
        : FLOWER_FAMILIES.filter((f) => f.category === collectionCategory),
    [collectionCategory],
  );

  const familyTiers = useMemo(() => getFamilyColorTiers(selectedFamily), [selectedFamily]);
  const familyRecipes = useMemo(() => getFamilyRecipes(selectedFamily), [selectedFamily]);

  // 切换花系时自动选中该花系最高代的稀有色作为默认反查目标
  const handleSelectFamily = (fam: FlowerFamilyId) => {
    setSelectedFamily(fam);
    const tiers = getFamilyColorTiers(fam);
    const rarest = tiers[tiers.length - 1];
    if (rarest) setSelectedTargetColor(rarest.color);
  };

  const breedingTree = useMemo(
    () => buildBreedingTree(selectedFamily, selectedTargetColor),
    [selectedFamily, selectedTargetColor],
  );

  const simTiers = useMemo(() => getFamilyColorTiers(simFamily), [simFamily]);
  const simRecipes = useMemo(() => getFamilyRecipes(simFamily), [simFamily]);
  const activeRecipe = useMemo(
    () => simRecipes.find((r) => r.id === activeRecipeId) ?? simRecipes[0],
    [simRecipes, activeRecipeId],
  );
  const isSelfCross = activeRecipe ? activeRecipe.parentA === activeRecipe.parentB : false;
  const byproductRiskColors = useMemo(
    () =>
      activeRecipe
        ? getRecipeByproductColors(
            activeRecipe.family,
            activeRecipe.parentA,
            activeRecipe.parentB,
            activeRecipe.result,
          )
        : [],
    [activeRecipe],
  );

  const effectiveRate = useMemo(
    () => computeEffectiveBreedingRate(baseRatePct / 100, guestWaterCount, npcWaterCount),
    [baseRatePct, guestWaterCount, npcWaterCount],
  );

  const effectiveQuantityMode: QuantityMode =
    spaceMode === 'unbounded' && quantityMode === 'unlimited'
      ? 'fixed_pair'
      : isSelfCross && quantityMode === 'auto_split'
        ? 'fixed_pair'
        : quantityMode;

  const solvedLayout = useMemo(() => {
    if (!activeRecipe) {
      return {
        rows: customRows,
        cols: customCols,
        cells: new Array<FlowerPlantCell | null>(customRows * customCols).fill(null),
        obstacles: customObstacles,
        boundaryMode,
        usedA: 0,
        usedB: 0,
        unusedA: 0,
        unusedB: 0,
      };
    }
    return solveOptimalFlowerLayout({
      family: activeRecipe.family,
      parentA: activeRecipe.parentA,
      parentB: activeRecipe.parentB,
      targetColor: activeRecipe.result,
      spaceMode,
      rows: customRows,
      cols: customCols,
      obstacles: customObstacles,
      boundaryMode,
      quantityMode: effectiveQuantityMode,
      countA,
      countB,
      totalCount,
      strictNoByproduct,
      objective,
      effectiveRate,
    });
  }, [
    activeRecipe,
    spaceMode,
    customRows,
    customCols,
    customObstacles,
    boundaryMode,
    effectiveQuantityMode,
    countA,
    countB,
    totalCount,
    strictNoByproduct,
    objective,
    effectiveRate,
  ]);

  const displayRows = spaceMode === 'unbounded' ? solvedLayout.rows : customRows;
  const displayCols = spaceMode === 'unbounded' ? solvedLayout.cols : customCols;
  const displayObstacles = spaceMode === 'unbounded' ? solvedLayout.obstacles : customObstacles;
  const displayBoundary: BoundaryMode = spaceMode === 'unbounded' ? 'open_grass' : boundaryMode;
  const displayCells =
    spaceMode === 'custom' && manualCells && manualCells.length === customRows * customCols
      ? manualCells
      : solvedLayout.cells;
  const isManualOverride =
    spaceMode === 'custom' && manualCells !== null && manualCells.length === customRows * customCols;

  const evaluation = useMemo(
    () =>
      evaluateGarden(displayRows, displayCols, displayCells, {
        obstacles: displayObstacles,
        boundaryMode: displayBoundary,
        targetFamily: activeRecipe?.family,
        targetColor: activeRecipe?.result,
      }),
    [displayRows, displayCols, displayCells, displayObstacles, displayBoundary, activeRecipe],
  );

  const yieldEstimate = useMemo(
    () =>
      estimateYieldDistribution(displayRows, displayCols, displayCells, {
        obstacles: displayObstacles,
        boundaryMode: displayBoundary,
        targetFamily: activeRecipe?.family,
        targetColor: activeRecipe?.result,
        baseRate: baseRatePct / 100,
        guestWaterCount,
        npcWaterCount,
      }),
    [
      displayRows,
      displayCols,
      displayCells,
      displayObstacles,
      displayBoundary,
      activeRecipe,
      baseRatePct,
      guestWaterCount,
      npcWaterCount,
    ],
  );

  const handleResizeCustomGarden = (nextRows: number, nextCols: number) => {
    const r = Math.max(3, Math.min(11, nextRows));
    const c = Math.max(3, Math.min(11, nextCols));
    setCustomObstacles((prev) => {
      const next = new Array<boolean>(r * c).fill(false);
      for (let y = 0; y < Math.min(r, customRows); y++) {
        for (let x = 0; x < Math.min(c, customCols); x++) {
          next[y * c + x] = prev[y * customCols + x] ?? false;
        }
      }
      return next;
    });
    setCustomRows(r);
    setCustomCols(c);
    setManualCells(null);
  };

  const handleEnterCustomFromSolved = () => {
    const targetR = Math.max(5, Math.min(11, solvedLayout.rows + 2));
    const targetC = Math.max(5, Math.min(11, solvedLayout.cols + 2));
    setCustomRows(targetR);
    setCustomCols(targetC);
    setCustomObstacles(new Array<boolean>(targetR * targetC).fill(false));
    setBoundaryMode('open_grass');
    setCustomTool('obstacle');
    setManualCells(null);
    setSpaceMode('custom');
  };

  const applyCustomCellAction = (index: number, isRightClick = false) => {
    if (spaceMode !== 'custom') return;
    if (customTool === 'obstacle') {
      const nextBlocked = !isRightClick;
      setCustomObstacles((prev) => {
        if (prev[index] === nextBlocked) return prev;
        const copy = [...prev];
        copy[index] = nextBlocked;
        return copy;
      });
      setManualCells(null);
      return;
    }

    // 手动摆花模式：障碍格不种花（右键可顺手清掉障碍）
    if (customObstacles[index]) {
      if (isRightClick) {
        setCustomObstacles((prev) => {
          const copy = [...prev];
          copy[index] = false;
          return copy;
        });
      }
      return;
    }

    setManualCells((prev) => {
      const base = prev && prev.length === customRows * customCols ? prev : [...solvedLayout.cells];
      const nextVal: FlowerPlantCell | null =
        isRightClick || brushColor === null ? null : { family: simFamily, color: brushColor };
      const curr = base[index];
      if (
        (curr === null && nextVal === null) ||
        (curr !== null &&
          nextVal !== null &&
          curr.family === nextVal.family &&
          curr.color === nextVal.color)
      ) {
        return prev;
      }
      const copy = [...base];
      copy[index] = nextVal;
      return copy;
    });
  };

  const handleSelectSimRecipe = (recipe: FlowerRecipe) => {
    setSimFamily(recipe.family);
    setActiveRecipeId(recipe.id);
    setBrushColor(recipe.parentA);
    setManualCells(null);
  };

  const handleSimulateRecipe = (recipe: FlowerRecipe) => {
    handleSelectSimRecipe(recipe);
    setTab('simulator');
  };

  const toggleOwned = (family: FlowerFamilyId, color: FlowerColorId) => {
    const key = flowerKey(family, color);
    setOwned((prev) => {
      const next = new Set(prev);
      if (next.has(key)) next.delete(key);
      else next.add(key);
      return next;
    });
  };

  const setFamilyOwnedAll = (family: FlowerFamilyId, selectAll: boolean) => {
    const tiers = getFamilyColorTiers(family);
    setOwned((prev) => {
      const next = new Set(prev);
      for (const tier of tiers) {
        const key = flowerKey(family, tier.color);
        if (selectAll || tier.generation === 0) next.add(key);
        else next.delete(key);
      }
      return next;
    });
  };

  const totalCatalogColors = useMemo(
    () => FLOWER_FAMILIES.reduce((sum, fam) => sum + getFamilyColorTiers(fam.id).length, 0),
    [],
  );
  const ownedPercent = Math.round((owned.size / Math.max(1, totalCatalogColors)) * 100);
  const nextUnlockables = useMemo(() => getNextUnlockableRecipes(owned), [owned]);
  const selectedTargetOwned = owned.has(flowerKey(selectedFamily, selectedTargetColor));

  if (!open) return null;

  return createPortal(
    <div
      className="fixed inset-0 z-[130] flex items-center justify-center bg-black/60 p-4 sm:p-6"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="flex max-h-[90vh] w-full max-w-6xl flex-col overflow-hidden rounded-2xl border border-border bg-bg-secondary shadow-2xl">
        {/* 顶部标题栏与页签切换 */}
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-border bg-bg-secondary px-6 py-4">
          <div className="flex items-center gap-3.5 min-w-0">
            <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-accent/15 text-accent shrink-0 border border-accent/25">
              <Flower2 className="h-6 w-6" />
            </div>
            <div className="min-w-0">
              <h2 className="text-lg font-bold tracking-tight text-text-primary">
                {t('flowerWorkbench.title')}
              </h2>
              <p className="mt-0.5 text-xs text-text-secondary truncate">
                {t('flowerWorkbench.subtitle')}
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2.5">
            <div className="flex items-center gap-1 rounded-xl border border-border/80 bg-bg-tertiary/70 p-1">
              {(
                [
                  { id: 'recipes', label: t('flowerWorkbench.tabRecipes'), icon: BookOpen },
                  { id: 'simulator', label: t('flowerWorkbench.tabSimulator'), icon: Grid3X3 },
                  {
                    id: 'collection',
                    label: t('flowerWorkbench.tabCollection'),
                    badge: `${owned.size}/${totalCatalogColors}`,
                    icon: Sparkles,
                  },
                ] as const
              ).map((item) => {
                const Icon = item.icon;
                const active = tab === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => setTab(item.id)}
                    className={clsx(
                      'inline-flex items-center gap-2 rounded-lg px-4 py-2 text-sm font-semibold transition-all',
                      active
                        ? 'bg-accent text-on-accent shadow-xs'
                        : 'text-text-secondary hover:bg-bg-hover hover:text-text-primary',
                    )}
                  >
                    <Icon className="h-4 w-4" />
                    <span>{item.label}</span>
                    {'badge' in item && (
                      <span
                        className={clsx(
                          'rounded-full px-2 py-0.5 text-xs font-semibold tabular-nums',
                          active
                            ? 'bg-white/20 text-on-accent'
                            : 'bg-bg-primary text-text-secondary',
                        )}
                      >
                        {item.badge}
                      </span>
                    )}
                  </button>
                );
              })}
            </div>
            <button
              type="button"
              onClick={onClose}
              className="rounded-xl border border-transparent p-2 text-text-muted hover:border-border hover:bg-bg-hover hover:text-text-primary transition-colors"
              aria-label={t('flowerWorkbench.closeAria')}
            >
              <X className="h-5 w-5" />
            </button>
          </div>
        </div>

        {/* 主体滚动区 */}
        <div className="flex-1 overflow-y-auto p-6 space-y-5">
          {/* ── Tab 1: 配方与目标反查 ── */}
          {tab === 'recipes' && (
            <div className="space-y-5">
              {/* 花系筛选卡片 */}
              <div className="rounded-2xl border border-border bg-bg-primary p-4 space-y-3.5">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="flex flex-wrap items-center gap-2">
                    {FLOWER_CATEGORIES.map((cat) => (
                      <button
                        key={cat.id}
                        type="button"
                        onClick={() => {
                          setCategory(cat.id);
                          const list =
                            cat.id === 'all'
                              ? FLOWER_FAMILIES
                              : FLOWER_FAMILIES.filter((f) => f.category === cat.id);
                          if (list.length > 0 && !list.some((f) => f.id === selectedFamily)) {
                            handleSelectFamily(list[0].id);
                          }
                        }}
                        className={clsx(
                          'rounded-lg px-3.5 py-1.5 text-sm font-medium transition-colors border',
                          category === cat.id
                            ? 'bg-accent/15 text-accent border-accent/45 font-semibold'
                            : 'bg-bg-secondary text-text-secondary border-border/60 hover:bg-bg-hover hover:text-text-primary',
                        )}
                      >
                        {getFlowerCategoryLabel(cat.id)}
                      </button>
                    ))}
                  </div>
                  <span className="text-xs text-text-secondary">
                    {t('flowerWorkbench.familyCountHint', { count: filteredFamilies.length })}
                  </span>
                </div>

                <div className="flex flex-wrap gap-2">
                  {filteredFamilies.map((fam) => {
                    const active = fam.id === selectedFamily;
                    const tiers = getFamilyColorTiers(fam.id);
                    const famOwned = tiers.filter((item) => owned.has(flowerKey(fam.id, item.color))).length;
                    return (
                      <button
                        key={fam.id}
                        type="button"
                        onClick={() => handleSelectFamily(fam.id)}
                        className={clsx(
                          'inline-flex items-center gap-2 rounded-xl border px-3.5 py-2 text-sm font-semibold transition-all',
                          active
                            ? 'border-accent bg-accent text-on-accent shadow-xs'
                            : 'border-border bg-bg-secondary text-text-primary hover:border-accent/45 hover:bg-bg-hover',
                        )}
                      >
                        <span>{getFamilyName(fam.id)}</span>
                        <span
                          className={clsx(
                            'rounded-full px-2 py-0.5 text-xs font-medium tabular-nums',
                            active
                              ? 'bg-white/20 text-on-accent'
                              : famOwned === tiers.length
                                ? 'bg-success/15 text-success'
                                : 'bg-bg-tertiary text-text-secondary',
                          )}
                        >
                          {famOwned}/{tiers.length}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
                {/* 左侧：目标花色与该花系全部配方 */}
                <div className="lg:col-span-5 space-y-5">
                  <div className="rounded-2xl border border-border bg-bg-primary p-5 space-y-4">
                    <div className="flex items-center justify-between gap-2">
                      <h3 className="text-base font-semibold text-text-primary">
                        {t('flowerWorkbench.selectTargetTitle', {
                          family: getFamilyName(selectedFamily),
                        })}
                      </h3>
                      <span className="rounded-full bg-bg-tertiary px-2.5 py-0.5 text-xs font-medium text-text-secondary">
                        {t('flowerWorkbench.totalColors', { count: familyTiers.length })}
                      </span>
                    </div>

                    <div className="grid grid-cols-2 gap-2.5">
                      {familyTiers.map(({ color, generation }) => {
                        const isTarget = selectedTargetColor === color;
                        const isColorOwned = owned.has(flowerKey(selectedFamily, color));
                        return (
                          <button
                            key={color}
                            type="button"
                            onClick={() => setSelectedTargetColor(color)}
                            className={clsx(
                              'flex items-center justify-between gap-2 rounded-xl border px-3 py-2.5 text-left transition-all',
                              isTarget
                                ? 'border-accent ring-2 ring-accent/30 bg-accent/10'
                                : 'border-border bg-bg-secondary hover:border-accent/40 hover:bg-bg-hover',
                            )}
                          >
                            <ColorChip family={selectedFamily} color={color} size="sm" />
                            <div className="flex items-center gap-1.5 shrink-0">
                              <span className="text-xs font-medium text-text-secondary">
                                {generation === 0
                                  ? t('flowerWorkbench.genBase')
                                  : t('flowerWorkbench.genN', { n: generation })}
                              </span>
                              {isColorOwned && <Check className="h-3.5 w-3.5 text-success" />}
                            </div>
                          </button>
                        );
                      })}
                    </div>
                  </div>

                  <div className="rounded-2xl border border-border bg-bg-primary p-5 space-y-3.5">
                    <div className="flex items-center justify-between">
                      <h3 className="text-base font-semibold text-text-primary">
                        {t('flowerWorkbench.allFamilyRecipes')}
                      </h3>
                      <span className="text-xs text-text-secondary">
                        {t('flowerWorkbench.formulaCount', { count: familyRecipes.length })}
                      </span>
                    </div>
                    <div className="space-y-2.5">
                      {familyRecipes.map((recipe) => (
                        <div
                          key={recipe.id}
                          className="flex items-center justify-between gap-2.5 rounded-xl border border-border/70 bg-bg-secondary/80 px-3.5 py-2.5"
                        >
                          <div className="flex flex-wrap items-center gap-1.5 text-sm">
                            <ColorChip family={recipe.family} color={recipe.parentA} size="sm" />
                            <span className="text-text-muted font-bold">+</span>
                            <ColorChip family={recipe.family} color={recipe.parentB} size="sm" />
                            <ArrowRight className="h-4 w-4 text-text-muted" />
                            <ColorChip family={recipe.family} color={recipe.result} size="sm" />
                          </div>
                          <button
                            type="button"
                            onClick={() => handleSimulateRecipe(recipe)}
                            className="shrink-0 rounded-lg border border-accent/35 bg-accent/10 px-2.5 py-1 text-xs font-semibold text-accent hover:bg-accent/20 transition-colors"
                          >
                            {t('flowerWorkbench.layoutShort')}
                          </button>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>

                {/* 右侧：递归多代反查路线树 + 浇水速查 */}
                <div className="lg:col-span-7 space-y-5">
                  <div className="rounded-2xl border border-border bg-bg-primary p-5 space-y-4">
                    <div className="flex flex-wrap items-center justify-between gap-3 border-b border-border/70 pb-3.5">
                      <div className="flex items-center gap-2.5">
                        <h3 className="text-base font-bold text-text-primary">
                          {t('flowerWorkbench.breedingTreeTitle')}
                        </h3>
                        <span className="text-text-muted">·</span>
                        <span className="text-base font-semibold text-accent">
                          {getFlowerDisplayName(selectedFamily, selectedTargetColor)}
                        </span>
                      </div>
                      <button
                        type="button"
                        onClick={() => toggleOwned(selectedFamily, selectedTargetColor)}
                        className={clsx(
                          'inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-semibold transition-colors',
                          selectedTargetOwned
                            ? 'border-success/50 bg-success/15 text-success hover:bg-success/20'
                            : 'border-border bg-bg-secondary text-text-secondary hover:border-accent/40 hover:text-text-primary',
                        )}
                      >
                        <Check className="h-3.5 w-3.5" />
                        {selectedTargetOwned
                          ? t('flowerWorkbench.markedOwned')
                          : t('flowerWorkbench.markOwned')}
                      </button>
                    </div>

                    <BreedingTreeView
                      node={breedingTree}
                      owned={owned}
                      onSimulateRecipe={handleSimulateRecipe}
                    />
                  </div>

                  {/* 官方浇水杂交加成速查 */}
                  <div className="rounded-2xl border border-border bg-bg-primary p-5 space-y-3.5">
                    <div className="flex items-center gap-2">
                      <Droplets className="h-4.5 w-4.5 text-accent" />
                      <h3 className="text-base font-semibold text-text-primary">
                        {t('flowerWorkbench.waterBonusTitle')}
                      </h3>
                    </div>
                    <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                      <div className="rounded-xl border border-border/70 bg-bg-secondary/75 p-3.5 space-y-2">
                        <p className="text-sm font-semibold text-text-primary">
                          {t('flowerWorkbench.friendWater')}
                        </p>
                        <div className="grid grid-cols-4 gap-1.5">
                          {WATER_BONUS_INFO.guest.map((g) => (
                            <div
                              key={g.count}
                              className="rounded-lg bg-bg-primary px-2 py-1.5 text-center border border-border/60"
                            >
                              <div className="text-xs text-text-secondary">
                                {t('flowerWorkbench.waterCount', { count: g.count })}
                              </div>
                              <div className="text-sm font-bold text-accent tabular-nums">
                                +{g.percent}%
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>
                      <div className="rounded-xl border border-border/70 bg-bg-secondary/75 p-3.5 space-y-2">
                        <p className="text-sm font-semibold text-text-primary">
                          {t('flowerWorkbench.npcWater')}
                        </p>
                        <div className="grid grid-cols-4 gap-1.5">
                          {WATER_BONUS_INFO.npc.map((n) => (
                            <div
                              key={n.count}
                              className="rounded-lg bg-bg-primary px-2 py-1.5 text-center border border-border/60"
                            >
                              <div className="text-xs text-text-secondary">
                                {t('flowerWorkbench.waterCount', { count: n.count })}
                              </div>
                              <div className="text-sm font-bold text-accent tabular-nums">
                                +{n.percent}%
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* ── Tab 2: 空间 + 数量双约束排阵计算器 ── */}
          {tab === 'simulator' && (
            <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
              {/* 左侧：空间模式 + 交互网格 + 统计与概率分布 */}
              <div className="lg:col-span-7 space-y-4">
                {/* 空间模式切换栏 */}
                <div className="rounded-2xl border border-border bg-bg-primary p-4 space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2.5">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-sm font-semibold text-text-primary">
                        {t('flowerWorkbench.spaceModeLabel')}
                      </span>
                      <div className="inline-flex rounded-xl border border-border bg-bg-secondary p-0.5">
                        <button
                          type="button"
                          onClick={() => {
                            setSpaceMode('unbounded');
                            setManualCells(null);
                          }}
                          className={clsx(
                            'inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition-colors',
                            spaceMode === 'unbounded'
                              ? 'bg-accent text-on-accent shadow-xs'
                              : 'text-text-secondary hover:text-text-primary',
                          )}
                        >
                          <Maximize2 className="h-3.5 w-3.5" />
                          {t('flowerWorkbench.spaceUnbounded')}
                        </button>
                        <button
                          type="button"
                          onClick={() => {
                            setSpaceMode('custom');
                            setManualCells(null);
                          }}
                          className={clsx(
                            'inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition-colors',
                            spaceMode === 'custom'
                              ? 'bg-accent text-on-accent shadow-xs'
                              : 'text-text-secondary hover:text-text-primary',
                          )}
                        >
                          <Grid3X3 className="h-3.5 w-3.5" />
                          {t('flowerWorkbench.spaceCustom')}
                        </button>
                      </div>
                    </div>

                    {spaceMode === 'unbounded' ? (
                      <button
                        type="button"
                        onClick={handleEnterCustomFromSolved}
                        className="inline-flex items-center gap-1.5 rounded-lg border border-accent/40 bg-accent/10 px-3 py-1.5 text-xs font-semibold text-accent hover:bg-accent/20 transition-colors"
                      >
                        <SlidersHorizontal className="h-3.5 w-3.5" />
                        {t('flowerWorkbench.toCustomEdit')}
                      </button>
                    ) : (
                      <div className="flex flex-wrap items-center gap-1.5">
                        {isManualOverride && (
                          <button
                            type="button"
                            onClick={() => setManualCells(null)}
                            className="inline-flex items-center gap-1 rounded-lg border border-accent/45 bg-accent/12 px-2.5 py-1 text-xs font-semibold text-accent hover:bg-accent/20 transition-colors"
                          >
                            <Wand2 className="h-3.5 w-3.5" />
                            {t('flowerWorkbench.reSolveBtn')}
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={() => {
                            setCustomObstacles(new Array<boolean>(customRows * customCols).fill(false));
                            setManualCells(null);
                          }}
                          className="inline-flex items-center gap-1 rounded-lg border border-border bg-bg-secondary px-2.5 py-1 text-xs font-medium text-text-secondary hover:bg-bg-hover hover:text-text-primary transition-colors"
                        >
                          <RotateCcw className="h-3.5 w-3.5" />
                          {t('flowerWorkbench.clearObstacles')}
                        </button>
                        <button
                          type="button"
                          onClick={() => {
                            setCustomTool('plant');
                            setManualCells(new Array<FlowerPlantCell | null>(customRows * customCols).fill(null));
                          }}
                          className="inline-flex items-center gap-1 rounded-lg border border-border bg-bg-secondary px-2.5 py-1 text-xs font-medium text-text-secondary hover:border-error/40 hover:bg-error/10 hover:text-error transition-colors"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                          {t('flowerWorkbench.clearGarden')}
                        </button>
                      </div>
                    )}
                  </div>

                  {spaceMode === 'unbounded' ? (
                    <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-success/30 bg-success/8 px-3 py-2 text-xs text-text-secondary">
                      <span>{t('flowerWorkbench.unboundedBanner')}</span>
                      <span className="shrink-0 rounded-md bg-bg-primary px-2 py-0.5 font-mono font-semibold text-text-primary border border-border/60">
                        {t('flowerWorkbench.compactSize', {
                          rows: evaluation.boundingBoxRows || displayRows,
                          cols: evaluation.boundingBoxCols || displayCols,
                        })}
                      </span>
                    </div>
                  ) : (
                    <div className="flex flex-wrap items-center justify-between gap-2.5 pt-1 border-t border-border/60">
                      {/* 尺寸预设 + 自定义行列 */}
                      <div className="flex flex-wrap items-center gap-1.5 text-xs">
                        <span className="font-semibold text-text-secondary">
                          {t('flowerWorkbench.gardenSize')}
                        </span>
                        {GARDEN_SIZE_PRESETS.map((preset) => {
                          const active = customRows === preset.rows && customCols === preset.cols;
                          return (
                            <button
                              key={preset.label}
                              type="button"
                              onClick={() => handleResizeCustomGarden(preset.rows, preset.cols)}
                              className={clsx(
                                'rounded-lg px-2 py-1 font-semibold transition-colors border',
                                active
                                  ? 'border-accent bg-accent text-on-accent'
                                  : 'border-border bg-bg-secondary text-text-secondary hover:bg-bg-hover hover:text-text-primary',
                              )}
                            >
                              {preset.label}
                            </button>
                          );
                        })}
                        <select
                          value={customRows}
                          onChange={(e) => handleResizeCustomGarden(Number(e.target.value), customCols)}
                          className="rounded-lg border border-border bg-bg-secondary px-2 py-1 text-xs text-text-primary"
                        >
                          {[3, 4, 5, 6, 7, 8, 9, 10, 11].map((n) => (
                            <option key={n} value={n}>
                              {t('flowerWorkbench.rowsN', { n })}
                            </option>
                          ))}
                        </select>
                        <span className="text-text-muted font-semibold">×</span>
                        <select
                          value={customCols}
                          onChange={(e) => handleResizeCustomGarden(customRows, Number(e.target.value))}
                          className="rounded-lg border border-border bg-bg-secondary px-2 py-1 text-xs text-text-primary"
                        >
                          {[3, 4, 5, 6, 7, 8, 9, 10, 11].map((n) => (
                            <option key={n} value={n}>
                              {t('flowerWorkbench.colsN', { n })}
                            </option>
                          ))}
                        </select>
                      </div>

                      {/* 边界模式 + 绘制工具 */}
                      <div className="flex flex-wrap items-center gap-2">
                        <div className="inline-flex rounded-lg border border-border bg-bg-secondary p-0.5 text-xs">
                          <button
                            type="button"
                            onClick={() => {
                              setBoundaryMode('open_grass');
                              setManualCells(null);
                            }}
                            title={t('flowerWorkbench.boundaryOpenHint')}
                            className={clsx(
                              'rounded-md px-2.5 py-1 font-semibold transition-colors',
                              boundaryMode === 'open_grass'
                                ? 'bg-success/20 text-success'
                                : 'text-text-secondary hover:text-text-primary',
                            )}
                          >
                            {t('flowerWorkbench.boundaryOpenGrass')}
                          </button>
                          <button
                            type="button"
                            onClick={() => {
                              setBoundaryMode('walled');
                              setManualCells(null);
                            }}
                            title={t('flowerWorkbench.boundaryWalledHint')}
                            className={clsx(
                              'rounded-md px-2.5 py-1 font-semibold transition-colors',
                              boundaryMode === 'walled'
                                ? 'bg-bg-primary text-text-primary shadow-xs'
                                : 'text-text-secondary hover:text-text-primary',
                            )}
                          >
                            {t('flowerWorkbench.boundaryWalled')}
                          </button>
                        </div>

                        <div className="inline-flex rounded-lg border border-border bg-bg-secondary p-0.5 text-xs">
                          <button
                            type="button"
                            onClick={() => setCustomTool('obstacle')}
                            className={clsx(
                              'inline-flex items-center gap-1 rounded-md px-2.5 py-1 font-semibold transition-colors',
                              customTool === 'obstacle'
                                ? 'bg-accent text-on-accent'
                                : 'text-text-secondary hover:text-text-primary',
                            )}
                          >
                            <Ban className="h-3 w-3" />
                            {t('flowerWorkbench.obstacleTool')}
                          </button>
                          <button
                            type="button"
                            onClick={() => setCustomTool('plant')}
                            className={clsx(
                              'inline-flex items-center gap-1 rounded-md px-2.5 py-1 font-semibold transition-colors',
                              customTool === 'plant'
                                ? 'bg-accent text-on-accent'
                                : 'text-text-secondary hover:text-text-primary',
                            )}
                          >
                            <Flower2 className="h-3 w-3" />
                            {t('flowerWorkbench.plantTool')}
                          </button>
                        </div>
                      </div>
                    </div>
                  )}
                </div>

                {/* 交互式花田网格 */}
                <div className="rounded-2xl border border-border bg-bg-primary p-5 select-none space-y-3">
                  <div className="flex items-center justify-between gap-2 text-xs text-text-secondary">
                    <span>
                      {spaceMode === 'unbounded'
                        ? t('flowerWorkbench.boundaryOpenHint')
                        : boundaryMode === 'open_grass'
                          ? t('flowerWorkbench.boundaryOpenHint')
                          : t('flowerWorkbench.boundaryWalledHint')}
                    </span>
                    <div className="flex items-center gap-2">
                      {isManualOverride && (
                        <span className="rounded-full bg-warning/15 px-2.5 py-0.5 text-xs font-semibold text-warning">
                          {t('flowerWorkbench.manualEditedBadge')}
                        </span>
                      )}
                      {evaluation.boundingBoxRows > 0 && (
                        <span className="font-mono text-text-muted">
                          {t('flowerWorkbench.compactSize', {
                            rows: evaluation.boundingBoxRows,
                            cols: evaluation.boundingBoxCols,
                          })}
                        </span>
                      )}
                    </div>
                  </div>

                  {(() => {
                    const showHalo = spaceMode === 'unbounded';
                    const gridRows = showHalo ? displayRows + 2 : displayRows;
                    const gridCols = showHalo ? displayCols + 2 : displayCols;
                    const compactText = gridCols >= 8;

                    return (
                      <div
                        className={clsx(
                          'mx-auto rounded-2xl p-2.5 transition-colors',
                          spaceMode === 'custom' && boundaryMode === 'walled'
                            ? 'border-2 border-text-muted/45 bg-bg-secondary/40'
                            : 'border-2 border-dashed border-success/40 bg-success/5',
                        )}
                        style={{
                          maxWidth: `${Math.min(gridCols * 72 + 24, 640)}px`,
                        }}
                      >
                        <div
                          className="grid gap-1.5"
                          style={{
                            gridTemplateColumns: `repeat(${gridCols}, minmax(0, 1fr))`,
                          }}
                        >
                          {Array.from({ length: gridRows * gridCols }, (_, renderIdx) => {
                            const rr = Math.floor(renderIdx / gridCols);
                            const rc = renderIdx % gridCols;

                            if (
                              showHalo &&
                              (rr === 0 || rr === gridRows - 1 || rc === 0 || rc === gridCols - 1)
                            ) {
                              return (
                                <div
                                  key={`halo-${renderIdx}`}
                                  className="aspect-square rounded-lg border border-dashed border-success/35 bg-success/8 flex items-center justify-center text-[10px] font-medium text-success/75"
                                  title={t('flowerWorkbench.boundaryOpenHint')}
                                >
                                  {t('flowerWorkbench.grassMarginBadge')}
                                </div>
                              );
                            }

                            const r = showHalo ? rr - 1 : rr;
                            const c = showHalo ? rc - 1 : rc;
                            const idx = r * displayCols + c;
                            const isObstacle = Boolean(displayObstacles[idx]);
                            const cell = isObstacle ? null : displayCells[idx];
                            const info = evaluation.perCell[idx];
                            const sw = cell ? COLOR_SWATCHES[cell.color] : null;

                            return (
                              <button
                                key={idx}
                                type="button"
                                disabled={spaceMode === 'unbounded'}
                                onMouseDown={(e) => {
                                  if (spaceMode !== 'custom') return;
                                  e.preventDefault();
                                  setIsPainting(true);
                                  applyCustomCellAction(idx, e.button === 2);
                                }}
                                onMouseEnter={(e) => {
                                  if (spaceMode === 'custom' && isPainting) {
                                    applyCustomCellAction(idx, (e.buttons & 2) !== 0);
                                  }
                                }}
                                onContextMenu={(e) => {
                                  if (spaceMode !== 'custom') return;
                                  e.preventDefault();
                                  applyCustomCellAction(idx, true);
                                }}
                                title={
                                  isObstacle
                                    ? t('flowerWorkbench.obstacleCellTooltip')
                                    : cell
                                      ? info?.blocked
                                        ? t('flowerWorkbench.cellBlockedTooltip', {
                                            name: getFlowerDisplayName(cell.family, cell.color),
                                          })
                                        : t('flowerWorkbench.cellActiveTooltip', {
                                            name: getFlowerDisplayName(cell.family, cell.color),
                                            target: info?.targetJudgments ?? 0,
                                            byproduct:
                                              (info?.byproductJudgments ?? 0) > 0
                                                ? t('flowerWorkbench.cellByproductSuffix', {
                                                    count: info?.byproductJudgments ?? 0,
                                                  })
                                                : '',
                                          })
                                      : t('flowerWorkbench.emptyCellTooltip')
                                }
                                className={clsx(
                                  'relative aspect-square rounded-xl border-2 transition-all flex flex-col items-center justify-center p-1 text-center',
                                  isObstacle
                                    ? 'border-text-muted/40 bg-bg-tertiary text-text-muted'
                                    : cell
                                      ? info?.blocked
                                        ? 'border-error ring-2 ring-error/45'
                                        : 'border-black/15 shadow-xs'
                                      : 'border-dashed border-border bg-bg-secondary/65',
                                  spaceMode === 'custom' && 'hover:border-accent/60 cursor-pointer',
                                )}
                                style={
                                  isObstacle
                                    ? {
                                        backgroundImage:
                                          'repeating-linear-gradient(135deg, transparent, transparent 6px, rgba(128,128,128,0.16) 6px, rgba(128,128,128,0.16) 12px)',
                                      }
                                    : sw
                                      ? {
                                          background: sw.accent
                                            ? `linear-gradient(135deg, ${sw.bg} 55%, ${sw.accent} 100%)`
                                            : sw.bg,
                                          color: sw.fg,
                                        }
                                      : undefined
                                }
                              >
                                {isObstacle ? (
                                  <>
                                    <Ban className="h-3.5 w-3.5 opacity-75" />
                                    {!compactText && (
                                      <span className="mt-0.5 text-[10px] font-semibold opacity-75">
                                        {t('flowerWorkbench.obstacleBadge')}
                                      </span>
                                    )}
                                  </>
                                ) : cell ? (
                                  <>
                                    <span
                                      className={clsx(
                                        'font-bold leading-tight truncate max-w-full',
                                        compactText ? 'text-[10px]' : 'text-xs',
                                      )}
                                    >
                                      {getColorName(cell.family, cell.color)}
                                    </span>
                                    {info?.blocked ? (
                                      <span className="mt-0.5 rounded bg-error px-1 py-0.5 text-[10px] font-semibold text-white leading-none">
                                        {t('flowerWorkbench.blockedBadge')}
                                      </span>
                                    ) : (
                                      <span className="mt-0.5 inline-flex items-center gap-0.5 rounded bg-black/22 px-1 py-0.5 text-[10px] font-mono font-semibold leading-none">
                                        ×{info?.targetJudgments ?? 0}
                                        {(info?.byproductJudgments ?? 0) > 0 && (
                                          <span className="text-amber-200">
                                            +{info?.byproductJudgments}
                                          </span>
                                        )}
                                      </span>
                                    )}
                                  </>
                                ) : (
                                  <span
                                    className={clsx(
                                      'font-medium text-text-muted/75',
                                      compactText ? 'text-[10px]' : 'text-xs',
                                    )}
                                  >
                                    {t('flowerWorkbench.emptyBadge')}
                                  </span>
                                )}
                              </button>
                            );
                          })}
                        </div>
                      </div>
                    );
                  })()}

                  <p className="text-center text-xs text-text-secondary">
                    {spaceMode === 'unbounded'
                      ? t('flowerWorkbench.paintHintUnbounded')
                      : customTool === 'obstacle'
                        ? t('flowerWorkbench.paintHintObstacle')
                        : t('flowerWorkbench.paintHintFlower')}
                  </p>

                  {!isManualOverride && solvedLayout.unusedA + solvedLayout.unusedB > 0 && (
                    <div className="flex items-start gap-2 rounded-xl border border-warning/35 bg-warning/10 px-3 py-2 text-xs text-warning leading-relaxed">
                      <Info className="h-4 w-4 mt-0.5 shrink-0" />
                      <span>
                        {t('flowerWorkbench.unusedFlowersHint', {
                          used: solvedLayout.usedA + solvedLayout.usedB,
                          unused: solvedLayout.unusedA + solvedLayout.unusedB,
                        })}
                      </span>
                    </div>
                  )}
                </div>

                {/* 4 联核心统计 */}
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                  <div className="rounded-2xl border border-border bg-bg-primary px-3.5 py-3">
                    <p className="text-xs font-medium text-text-secondary">
                      {t('flowerWorkbench.targetJudgments')}
                    </p>
                    <p className="mt-1 text-2xl font-bold text-accent tabular-nums">
                      {evaluation.targetJudgments}
                    </p>
                  </div>
                  <div className="rounded-2xl border border-border bg-bg-primary px-3.5 py-3">
                    <p className="text-xs font-medium text-text-secondary">
                      {t('flowerWorkbench.byproductJudgments')}
                    </p>
                    <p
                      className={clsx(
                        'mt-1 text-2xl font-bold tabular-nums',
                        evaluation.byproductJudgments > 0 ? 'text-warning' : 'text-success',
                      )}
                    >
                      {evaluation.byproductJudgments}
                    </p>
                  </div>
                  <div className="rounded-2xl border border-border bg-bg-primary px-3.5 py-3">
                    <p className="text-xs font-medium text-text-secondary">
                      {t('flowerWorkbench.plantedAndSlots')}
                    </p>
                    <p className="mt-1 text-2xl font-bold text-text-primary tabular-nums">
                      {evaluation.plantedCount}{' '}
                      <span className="text-sm font-medium text-text-muted">
                        / {evaluation.activeSpawnSlots}
                      </span>
                    </p>
                  </div>
                  <div className="rounded-2xl border border-border bg-bg-primary px-3.5 py-3">
                    <p className="text-xs font-medium text-text-secondary">
                      {t('flowerWorkbench.blockedCount')}
                    </p>
                    <p
                      className={clsx(
                        'mt-1 text-2xl font-bold tabular-nums',
                        evaluation.blockedCount > 0 ? 'text-error' : 'text-success',
                      )}
                    >
                      {evaluation.blockedCount}
                    </p>
                  </div>
                </div>

                {/* 次日产出期望与概率分布估算卡片 */}
                <div className="rounded-2xl border border-border bg-bg-primary p-4 space-y-3.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <BarChart3 className="h-4.5 w-4.5 text-accent" />
                      <h3 className="text-sm font-semibold text-text-primary">
                        {t('flowerWorkbench.probPanelTitle')}
                      </h3>
                    </div>
                    <span className="rounded-lg bg-accent/12 px-2.5 py-1 text-xs font-semibold text-accent tabular-nums">
                      {t('flowerWorkbench.effectiveRateLabel')}：
                      {(yieldEstimate.effectiveRate * 100).toFixed(1)}%
                    </span>
                  </div>

                  {/* 服务端未公开基础概率的透明说明 */}
                  <div className="flex items-start gap-2 rounded-xl border border-border/80 bg-bg-secondary/75 px-3 py-2 text-xs text-text-secondary leading-relaxed">
                    <Info className="h-4 w-4 mt-0.5 shrink-0 text-accent" />
                    <span>{t('flowerWorkbench.probDisclaimer')}</span>
                  </div>

                  {/* 浇水加成选择 + 单次基础成功率参考滑块 */}
                  <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                    <div className="space-y-1.5">
                      <div className="flex items-center justify-between text-xs">
                        <span className="font-medium text-text-secondary">
                          {t('flowerWorkbench.friendWater')}
                        </span>
                        <span className="font-semibold text-accent tabular-nums">
                          +{getWaterBonusPct('guest', guestWaterCount)}%
                        </span>
                      </div>
                      <div className="grid grid-cols-5 gap-1">
                        {[0, 1, 2, 3, 4].map((n) => (
                          <button
                            key={n}
                            type="button"
                            onClick={() => setGuestWaterCount(n)}
                            className={clsx(
                              'rounded-lg border py-1 text-xs font-semibold tabular-nums transition-colors',
                              guestWaterCount === n
                                ? 'border-accent bg-accent text-on-accent'
                                : 'border-border bg-bg-secondary text-text-secondary hover:bg-bg-hover',
                            )}
                          >
                            {n === 0 ? '0' : t('flowerWorkbench.waterCount', { count: n })}
                          </button>
                        ))}
                      </div>
                    </div>

                    <div className="space-y-1.5">
                      <div className="flex items-center justify-between text-xs">
                        <span className="font-medium text-text-secondary">
                          {t('flowerWorkbench.npcWater')}
                        </span>
                        <span className="font-semibold text-accent tabular-nums">
                          +{getWaterBonusPct('npc', npcWaterCount)}%
                        </span>
                      </div>
                      <div className="grid grid-cols-5 gap-1">
                        {[0, 1, 2, 3, 4].map((n) => (
                          <button
                            key={n}
                            type="button"
                            onClick={() => setNpcWaterCount(n)}
                            className={clsx(
                              'rounded-lg border py-1 text-xs font-semibold tabular-nums transition-colors',
                              npcWaterCount === n
                                ? 'border-accent bg-accent text-on-accent'
                                : 'border-border bg-bg-secondary text-text-secondary hover:bg-bg-hover',
                            )}
                          >
                            {n === 0 ? '0' : t('flowerWorkbench.waterCount', { count: n })}
                          </button>
                        ))}
                      </div>
                    </div>
                  </div>

                  <div className="space-y-1">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-medium text-text-secondary">
                        {t('flowerWorkbench.baseRateLabel')}
                      </span>
                      <span className="font-mono font-semibold text-text-primary tabular-nums">
                        {baseRatePct}%
                      </span>
                    </div>
                    <input
                      type="range"
                      min={2}
                      max={25}
                      step={1}
                      value={baseRatePct}
                      onChange={(e) => setBaseRatePct(Number(e.target.value))}
                      className="w-full accent-[var(--color-accent)] cursor-pointer"
                    />
                  </div>

                  {/* 期望 / 不空军率 / 撞格损耗 */}
                  <div className="grid grid-cols-3 gap-2.5">
                    <div className="rounded-xl border border-border/70 bg-bg-secondary/75 px-3 py-2.5">
                      <p className="text-[11px] font-medium text-text-secondary">
                        {t('flowerWorkbench.expectedDailyYield')}
                      </p>
                      <p className="mt-0.5 text-lg font-bold text-accent tabular-nums">
                        {t('flowerWorkbench.expectedUnit', {
                          value: yieldEstimate.expectedTargetYield.toFixed(2),
                        })}
                      </p>
                    </div>
                    <div className="rounded-xl border border-border/70 bg-bg-secondary/75 px-3 py-2.5">
                      <p className="text-[11px] font-medium text-text-secondary">
                        {t('flowerWorkbench.atLeastOneProb')}
                      </p>
                      <p className="mt-0.5 text-lg font-bold text-success tabular-nums">
                        {(yieldEstimate.atLeastOneProb * 100).toFixed(1)}%
                      </p>
                    </div>
                    <div className="rounded-xl border border-border/70 bg-bg-secondary/75 px-3 py-2.5">
                      <p className="text-[11px] font-medium text-text-secondary">
                        {t('flowerWorkbench.collisionLossLabel')}
                      </p>
                      <p
                        className={clsx(
                          'mt-0.5 text-lg font-bold tabular-nums',
                          yieldEstimate.collisionLoss >= 0.15 ? 'text-warning' : 'text-text-primary',
                        )}
                      >
                        {t('flowerWorkbench.collisionLossValue', {
                          value: yieldEstimate.collisionLoss.toFixed(2),
                        })}
                      </p>
                    </div>
                  </div>

                  {/* 概率分布柱状图 */}
                  <div className="space-y-2 pt-1">
                    <p className="text-xs font-semibold text-text-secondary">
                      {t('flowerWorkbench.distributionChartTitle')}
                    </p>
                    <div className="space-y-1.5">
                      {yieldEstimate.distribution.map((bin) => {
                        const pct = Math.max(0, Math.min(100, bin.prob * 100));
                        return (
                          <div key={bin.label} className="flex items-center gap-2.5 text-xs">
                            <span className="w-12 shrink-0 text-right font-medium text-text-secondary tabular-nums">
                              {t('flowerWorkbench.distributionBinLabel', { label: bin.label })}
                            </span>
                            <div className="h-3.5 flex-1 overflow-hidden rounded-md bg-bg-tertiary">
                              <div
                                className={clsx(
                                  'h-full rounded-md transition-all duration-200',
                                  bin.count === 0 ? 'bg-text-muted/45' : 'bg-accent',
                                )}
                                style={{ width: `${Math.max(pct > 0.2 ? 1.5 : 0, pct)}%` }}
                              />
                            </div>
                            <span className="w-12 shrink-0 font-mono font-semibold text-text-primary tabular-nums">
                              {pct.toFixed(1)}%
                            </span>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                </div>

                {/* 可触发杂交产出明细 */}
                {evaluation.outcomeCounts.length > 0 && (
                  <div className="rounded-2xl border border-border bg-bg-primary p-4 space-y-3">
                    <h3 className="text-sm font-semibold text-text-primary">
                      {t('flowerWorkbench.outcomesTitle')}
                    </h3>
                    <div className="flex flex-wrap gap-2">
                      {evaluation.outcomeCounts.map((item) => (
                        <div
                          key={flowerKey(item.family, item.color)}
                          className={clsx(
                            'inline-flex items-center gap-2 rounded-xl border px-3 py-1.5 text-xs',
                            item.isTarget
                              ? 'border-accent/45 bg-accent/10'
                              : 'border-warning/40 bg-warning/10',
                          )}
                        >
                          <ColorChip family={item.family} color={item.color} size="sm" showFamily />
                          <span
                            className={clsx(
                              'rounded px-1.5 py-0.5 text-[10px] font-semibold',
                              item.isTarget
                                ? 'bg-accent text-on-accent'
                                : 'bg-warning/20 text-warning',
                            )}
                          >
                            {item.isTarget
                              ? t('flowerWorkbench.targetTag')
                              : t('flowerWorkbench.byproductTag')}
                          </span>
                          <span className="font-mono font-bold text-text-primary tabular-nums">
                            {t('flowerWorkbench.judgmentsCount', { count: item.judgments })}
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>

              {/* 右侧：配方选择 + 数量滑块与求解约束 + 手动画笔 */}
              <div className="lg:col-span-5 space-y-4">
                {/* 1. 目标配方选择 */}
                <div className="rounded-2xl border border-border bg-bg-primary p-4 space-y-3">
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <Wand2 className="h-4 w-4 text-accent" />
                      <h3 className="text-sm font-semibold text-text-primary">
                        {t('flowerWorkbench.targetRecipeTitle')}
                      </h3>
                    </div>
                    <select
                      value={simFamily}
                      onChange={(e) => {
                        const fam = e.target.value as FlowerFamilyId;
                        setSimFamily(fam);
                        const firstRecipe = getFamilyRecipes(fam)[0];
                        if (firstRecipe) {
                          setActiveRecipeId(firstRecipe.id);
                          setBrushColor(firstRecipe.parentA);
                        }
                        setManualCells(null);
                      }}
                      className="rounded-lg border border-border bg-bg-secondary px-2.5 py-1 text-xs font-semibold text-text-primary"
                    >
                      {FLOWER_FAMILIES.map((f) => (
                        <option key={f.id} value={f.id}>
                          {getFamilyName(f.id)}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="space-y-2">
                    {simRecipes.map((recipe) => {
                      const active = activeRecipe?.id === recipe.id;
                      return (
                        <button
                          key={recipe.id}
                          type="button"
                          onClick={() => handleSelectSimRecipe(recipe)}
                          className={clsx(
                            'flex w-full items-center justify-between gap-2 rounded-xl border px-3 py-2 text-left transition-all',
                            active
                              ? 'border-accent bg-accent/12 ring-1 ring-accent/35'
                              : 'border-border bg-bg-secondary/75 hover:border-accent/45 hover:bg-bg-hover',
                          )}
                        >
                          <div className="flex flex-wrap items-center gap-1.5 text-sm">
                            <ColorChip family={recipe.family} color={recipe.parentA} size="sm" />
                            <span className="text-text-muted font-bold">+</span>
                            <ColorChip family={recipe.family} color={recipe.parentB} size="sm" />
                            <ArrowRight className="h-3.5 w-3.5 text-text-muted" />
                            <ColorChip family={recipe.family} color={recipe.result} size="sm" />
                          </div>
                          {active && <Check className="h-4 w-4 text-accent shrink-0" />}
                        </button>
                      );
                    })}
                  </div>
                </div>

                {/* 2. 数量与求解约束（滑块实时求解） */}
                {activeRecipe && (
                  <div className="rounded-2xl border border-border bg-bg-primary p-4 space-y-4">
                    <div className="flex items-center gap-2">
                      <SlidersHorizontal className="h-4 w-4 text-accent" />
                      <h3 className="text-sm font-semibold text-text-primary">
                        {t('flowerWorkbench.quantityConstraintTitle')}
                      </h3>
                    </div>

                    {/* 数量约束模式切换 */}
                    <div className="flex flex-wrap gap-1.5">
                      <button
                        type="button"
                        onClick={() => {
                          setQuantityMode('fixed_pair');
                          setManualCells(null);
                        }}
                        className={clsx(
                          'rounded-lg border px-2.5 py-1.5 text-xs font-semibold transition-colors',
                          effectiveQuantityMode === 'fixed_pair'
                            ? 'border-accent bg-accent text-on-accent'
                            : 'border-border bg-bg-secondary text-text-secondary hover:text-text-primary',
                        )}
                      >
                        {isSelfCross
                          ? t('flowerWorkbench.qtyModeFixedSingle')
                          : t('flowerWorkbench.qtyModeFixedPair')}
                      </button>

                      {!isSelfCross && (
                        <button
                          type="button"
                          onClick={() => {
                            setQuantityMode('auto_split');
                            setManualCells(null);
                          }}
                          className={clsx(
                            'rounded-lg border px-2.5 py-1.5 text-xs font-semibold transition-colors',
                            effectiveQuantityMode === 'auto_split'
                              ? 'border-accent bg-accent text-on-accent'
                              : 'border-border bg-bg-secondary text-text-secondary hover:text-text-primary',
                          )}
                        >
                          {t('flowerWorkbench.qtyModeAutoSplit')}
                        </button>
                      )}

                      {spaceMode === 'custom' && (
                        <button
                          type="button"
                          onClick={() => {
                            setQuantityMode('unlimited');
                            setManualCells(null);
                          }}
                          className={clsx(
                            'rounded-lg border px-2.5 py-1.5 text-xs font-semibold transition-colors',
                            effectiveQuantityMode === 'unlimited'
                              ? 'border-accent bg-accent text-on-accent'
                              : 'border-border bg-bg-secondary text-text-secondary hover:text-text-primary',
                          )}
                        >
                          {t('flowerWorkbench.qtyModeUnlimited')}
                        </button>
                      )}
                    </div>

                    {/* 滑块区 */}
                    {effectiveQuantityMode === 'unlimited' ? (
                      <p className="rounded-xl border border-border/70 bg-bg-secondary/75 px-3 py-2.5 text-xs text-text-secondary">
                        {t('flowerWorkbench.unlimitedCustomHint')}
                      </p>
                    ) : effectiveQuantityMode === 'auto_split' && !isSelfCross ? (
                      <div className="space-y-3">
                        <div className="space-y-1.5">
                          <div className="flex items-center justify-between text-xs">
                            <span className="font-semibold text-text-primary">
                              {t('flowerWorkbench.totalCountLabel')}
                            </span>
                            <span className="font-mono font-bold text-accent tabular-nums">
                              {t('flowerWorkbench.unitPlant', { count: totalCount })}
                            </span>
                          </div>
                          <input
                            type="range"
                            min={2}
                            max={30}
                            step={1}
                            value={totalCount}
                            onChange={(e) => {
                              setTotalCount(Number(e.target.value));
                              setManualCells(null);
                            }}
                            className="w-full accent-[var(--color-accent)] cursor-pointer"
                          />
                        </div>
                        {solvedLayout.bestSplit && (
                          <div className="rounded-xl border border-accent/35 bg-accent/10 px-3 py-2 text-xs font-semibold text-accent">
                            {t('flowerWorkbench.recommendedSplit', {
                              nameA: getColorName(activeRecipe.family, activeRecipe.parentA),
                              countA: solvedLayout.bestSplit.countA,
                              nameB: getColorName(activeRecipe.family, activeRecipe.parentB),
                              countB: solvedLayout.bestSplit.countB,
                            })}
                          </div>
                        )}
                      </div>
                    ) : isSelfCross ? (
                      <div className="space-y-1.5">
                        <div className="flex items-center justify-between text-xs">
                          <span className="inline-flex items-center gap-1.5 font-semibold text-text-primary">
                            <ColorChip
                              family={activeRecipe.family}
                              color={activeRecipe.parentA}
                              size="sm"
                            />
                            {t('flowerWorkbench.parentCountLabel', {
                              name: getColorName(activeRecipe.family, activeRecipe.parentA),
                            })}
                          </span>
                          <span className="font-mono font-bold text-accent tabular-nums">
                            {t('flowerWorkbench.unitPlant', { count: countA })}
                          </span>
                        </div>
                        <input
                          type="range"
                          min={2}
                          max={28}
                          step={1}
                          value={countA}
                          onChange={(e) => {
                            setCountA(Number(e.target.value));
                            setManualCells(null);
                          }}
                          className="w-full accent-[var(--color-accent)] cursor-pointer"
                        />
                      </div>
                    ) : (
                      <div className="space-y-3">
                        <div className="space-y-1.5">
                          <div className="flex items-center justify-between text-xs">
                            <span className="inline-flex items-center gap-1.5 font-semibold text-text-primary">
                              <ColorChip
                                family={activeRecipe.family}
                                color={activeRecipe.parentA}
                                size="sm"
                              />
                              {t('flowerWorkbench.parentCountLabel', {
                                name: getColorName(activeRecipe.family, activeRecipe.parentA),
                              })}
                            </span>
                            <span className="font-mono font-bold text-accent tabular-nums">
                              {t('flowerWorkbench.unitPlant', { count: countA })}
                            </span>
                          </div>
                          <input
                            type="range"
                            min={1}
                            max={18}
                            step={1}
                            value={countA}
                            onChange={(e) => {
                              setCountA(Number(e.target.value));
                              setManualCells(null);
                            }}
                            className="w-full accent-[var(--color-accent)] cursor-pointer"
                          />
                        </div>

                        <div className="space-y-1.5">
                          <div className="flex items-center justify-between text-xs">
                            <span className="inline-flex items-center gap-1.5 font-semibold text-text-primary">
                              <ColorChip
                                family={activeRecipe.family}
                                color={activeRecipe.parentB}
                                size="sm"
                              />
                              {t('flowerWorkbench.parentCountLabel', {
                                name: getColorName(activeRecipe.family, activeRecipe.parentB),
                              })}
                            </span>
                            <span className="font-mono font-bold text-accent tabular-nums">
                              {t('flowerWorkbench.unitPlant', { count: countB })}
                            </span>
                          </div>
                          <input
                            type="range"
                            min={1}
                            max={18}
                            step={1}
                            value={countB}
                            onChange={(e) => {
                              setCountB(Number(e.target.value));
                              setManualCells(null);
                            }}
                            className="w-full accent-[var(--color-accent)] cursor-pointer"
                          />
                        </div>
                      </div>
                    )}

                    {/* 优化目标与严格防串色 */}
                    <div className="space-y-2.5 pt-2 border-t border-border/60">
                      <div className="flex items-center justify-between gap-2 text-xs">
                        <span className="font-medium text-text-secondary">
                          {t('flowerWorkbench.objectiveLabel')}
                        </span>
                        <div className="inline-flex rounded-lg border border-border bg-bg-secondary p-0.5">
                          <button
                            type="button"
                            onClick={() => {
                              setObjective('max_judgments');
                              setManualCells(null);
                            }}
                            className={clsx(
                              'rounded-md px-2.5 py-1 font-semibold transition-colors',
                              objective === 'max_judgments'
                                ? 'bg-accent text-on-accent'
                                : 'text-text-secondary hover:text-text-primary',
                            )}
                          >
                            {t('flowerWorkbench.objectiveJudgments')}
                          </button>
                          <button
                            type="button"
                            onClick={() => {
                              setObjective('max_expected');
                              setManualCells(null);
                            }}
                            className={clsx(
                              'rounded-md px-2.5 py-1 font-semibold transition-colors',
                              objective === 'max_expected'
                                ? 'bg-accent text-on-accent'
                                : 'text-text-secondary hover:text-text-primary',
                            )}
                          >
                            {t('flowerWorkbench.objectiveExpected')}
                          </button>
                        </div>
                      </div>

                      {!isSelfCross && (
                        <label className="flex items-center gap-2 text-xs font-medium text-text-primary cursor-pointer select-none">
                          <input
                            type="checkbox"
                            checked={strictNoByproduct}
                            onChange={(e) => {
                              setStrictNoByproduct(e.target.checked);
                              setManualCells(null);
                            }}
                            className="h-3.5 w-3.5 rounded accent-[var(--color-accent)]"
                          />
                          <span>{t('flowerWorkbench.strictNoByproductLabel')}</span>
                        </label>
                      )}

                      {byproductRiskColors.length > 0 && (
                        <div className="flex items-start gap-2 rounded-xl border border-warning/35 bg-warning/10 p-2.5 text-xs text-warning leading-relaxed">
                          <AlertTriangle className="h-3.5 w-3.5 mt-0.5 shrink-0" />
                          <span>
                            {t('flowerWorkbench.byproductRiskNotice', {
                              colors: byproductRiskColors
                                .map((c) => getColorName(activeRecipe.family, c))
                                .join(' / '),
                            })}
                          </span>
                        </div>
                      )}
                    </div>
                  </div>
                )}

                {/* 3. 手动微调画笔（自由圈定地形模式下展示） */}
                {spaceMode === 'custom' && (
                  <div className="rounded-2xl border border-border bg-bg-primary p-4 space-y-3">
                    <div className="flex items-center justify-between gap-2">
                      <h3 className="text-sm font-semibold text-text-primary">
                        {t('flowerWorkbench.brushSectionTitle')}
                      </h3>
                      <span className="text-xs text-text-secondary">
                        {getFamilyName(simFamily)}
                      </span>
                    </div>

                    <div className="flex flex-wrap gap-1.5">
                      <button
                        type="button"
                        onClick={() => {
                          setCustomTool('plant');
                          setBrushColor(null);
                        }}
                        className={clsx(
                          'inline-flex items-center gap-1 rounded-xl border px-2.5 py-1.5 text-xs font-semibold transition-colors',
                          customTool === 'plant' && brushColor === null
                            ? 'border-accent bg-accent text-on-accent'
                            : 'border-border bg-bg-secondary text-text-secondary hover:bg-bg-hover hover:text-text-primary',
                        )}
                      >
                        <Eraser className="h-3.5 w-3.5" />
                        {t('flowerWorkbench.eraser')}
                      </button>
                      {simTiers.map(({ color }) => (
                        <button
                          key={color}
                          type="button"
                          onClick={() => {
                            setCustomTool('plant');
                            setBrushColor(color);
                          }}
                          className={clsx(
                            'rounded-full border-2 p-0.5 transition-all',
                            customTool === 'plant' && brushColor === color
                              ? 'border-accent ring-2 ring-accent/35 scale-[1.03]'
                              : 'border-transparent hover:border-border',
                          )}
                        >
                          <ColorChip family={simFamily} color={color} size="sm" />
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                {evaluation.blockedCount > 0 && (
                  <div className="flex items-start gap-2 rounded-xl border border-error/35 bg-error/10 p-3 text-xs text-error leading-relaxed">
                    <AlertTriangle className="h-4 w-4 mt-0.5 shrink-0" />
                    <span>
                      {t('flowerWorkbench.blockedWarning', { count: evaluation.blockedCount })}
                    </span>
                  </div>
                )}
              </div>
            </div>
          )}

          {/* ── Tab 3: 收集进度 & 下一步推荐 ── */}
          {tab === 'collection' && (
            <div className="space-y-5">
              {/* 总进度横幅 */}
              <div className="rounded-2xl border border-border bg-bg-primary p-5 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <h3 className="text-base font-bold text-text-primary">
                      {t('flowerWorkbench.collectionTitle')}
                    </h3>
                    <p className="mt-0.5 text-xs text-text-secondary">
                      {t('flowerWorkbench.collectionDesc')}
                    </p>
                  </div>
                  <div className="flex items-center gap-3">
                    <span className="text-lg font-bold text-accent tabular-nums">
                      {owned.size} / {totalCatalogColors}
                      <span className="ml-1.5 text-sm font-semibold text-text-secondary">
                        ({ownedPercent}%)
                      </span>
                    </span>
                    <button
                      type="button"
                      onClick={() => setOwned(new Set(getAllBaseFlowerKeys()))}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-border bg-bg-secondary px-3 py-1.5 text-xs font-medium text-text-secondary hover:bg-bg-hover hover:text-text-primary transition-colors"
                    >
                      <RotateCcw className="h-3.5 w-3.5" />
                      {t('flowerWorkbench.resetToBase')}
                    </button>
                  </div>
                </div>
                <div className="h-2.5 w-full overflow-hidden rounded-full bg-bg-tertiary">
                  <div
                    className="h-full rounded-full bg-accent transition-all duration-300"
                    style={{ width: `${ownedPercent}%` }}
                  />
                </div>
              </div>

              {/* 下一步可直接杂交出的新花 */}
              <div className="rounded-2xl border border-accent/35 bg-accent/8 p-5 space-y-3.5">
                <div className="flex items-center gap-2">
                  <Sparkles className="h-4.5 w-4.5 text-accent" />
                  <h3 className="text-base font-semibold text-text-primary">
                    {t('flowerWorkbench.nextUnlockablesTitle', { count: nextUnlockables.length })}
                  </h3>
                </div>
                {nextUnlockables.length > 0 ? (
                  <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                    {nextUnlockables.map((recipe) => (
                      <div
                        key={recipe.id}
                        className="flex items-center justify-between gap-3 rounded-xl border border-border bg-bg-primary px-4 py-3"
                      >
                        <div className="flex flex-wrap items-center gap-1.5 text-sm">
                          <span className="font-semibold text-text-primary mr-1">
                            {getFamilyName(recipe.family)}
                          </span>
                          <ColorChip family={recipe.family} color={recipe.parentA} size="sm" />
                          <span className="text-text-muted font-bold">+</span>
                          <ColorChip family={recipe.family} color={recipe.parentB} size="sm" />
                          <ArrowRight className="h-4 w-4 text-text-muted" />
                          <ColorChip family={recipe.family} color={recipe.result} size="sm" />
                        </div>
                        <button
                          type="button"
                          onClick={() => handleSimulateRecipe(recipe)}
                          className="shrink-0 inline-flex items-center gap-1.5 rounded-lg bg-accent/15 px-3 py-1.5 text-xs font-semibold text-accent hover:bg-accent/25 transition-colors"
                        >
                          <Wand2 className="h-3.5 w-3.5" />
                          {t('flowerWorkbench.goLayout')}
                        </button>
                      </div>
                    ))}
                  </div>
                ) : (
                  <p className="text-sm text-text-secondary">
                    {t('flowerWorkbench.noNextUnlockables')}
                  </p>
                )}
              </div>

              {/* 分类筛选 + 全花系收集勾选表 */}
              <div className="space-y-4">
                <div className="flex flex-wrap items-center gap-2">
                  {FLOWER_CATEGORIES.map((cat) => (
                    <button
                      key={cat.id}
                      type="button"
                      onClick={() => setCollectionCategory(cat.id)}
                      className={clsx(
                        'rounded-lg px-3.5 py-1.5 text-sm font-medium transition-colors border',
                        collectionCategory === cat.id
                          ? 'bg-accent/15 text-accent border-accent/45 font-semibold'
                          : 'bg-bg-primary text-text-secondary border-border hover:bg-bg-hover hover:text-text-primary',
                      )}
                    >
                      {getFlowerCategoryLabel(cat.id)}
                    </button>
                  ))}
                </div>

                <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                  {collectionFamilies.map((fam) => {
                    const tiers = getFamilyColorTiers(fam.id);
                    const famOwned = tiers.filter((item) => owned.has(flowerKey(fam.id, item.color))).length;
                    const allOwned = famOwned === tiers.length;
                    const famPct = Math.round((famOwned / Math.max(1, tiers.length)) * 100);
                    return (
                      <div
                        key={fam.id}
                        className="rounded-2xl border border-border bg-bg-primary p-4 space-y-3"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <div className="flex items-center gap-2.5">
                            <span className="text-base font-semibold text-text-primary">
                              {getFamilyName(fam.id)}
                            </span>
                            <span
                              className={clsx(
                                'rounded-full px-2.5 py-0.5 text-xs font-semibold tabular-nums',
                                allOwned
                                  ? 'bg-success/15 text-success'
                                  : 'bg-bg-tertiary text-text-secondary',
                              )}
                            >
                              {famOwned} / {tiers.length}
                            </span>
                          </div>
                          <button
                            type="button"
                            onClick={() => setFamilyOwnedAll(fam.id, !allOwned)}
                            className="text-xs font-semibold text-accent hover:underline"
                          >
                            {allOwned
                              ? t('flowerWorkbench.keepBaseOnly')
                              : t('flowerWorkbench.selectAllFamily')}
                          </button>
                        </div>

                        <div className="h-1.5 w-full overflow-hidden rounded-full bg-bg-tertiary">
                          <div
                            className={clsx(
                              'h-full rounded-full transition-all duration-200',
                              allOwned ? 'bg-success' : 'bg-accent',
                            )}
                            style={{ width: `${famPct}%` }}
                          />
                        </div>

                        <div className="flex flex-wrap gap-2">
                          {tiers.map(({ color }) => {
                            const checked = owned.has(flowerKey(fam.id, color));
                            return (
                              <button
                                key={color}
                                type="button"
                                onClick={() => toggleOwned(fam.id, color)}
                                className={clsx(
                                  'inline-flex items-center gap-1.5 rounded-xl border px-2 py-1 transition-all',
                                  checked
                                    ? 'border-success/55 bg-success/12 opacity-100'
                                    : 'border-border bg-bg-secondary opacity-55 hover:opacity-90',
                                )}
                              >
                                <ColorChip family={fam.id} color={color} size="sm" />
                                {checked && <Check className="h-3.5 w-3.5 text-success" />}
                              </button>
                            );
                          })}
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>,
    document.body,
  );
}

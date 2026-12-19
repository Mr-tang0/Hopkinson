<script setup>
import { ref, reactive, computed, onMounted, onUnmounted, provide, toRaw } from 'vue';
import * as echarts from 'echarts';
import { 
  InitSignalProcessor,
  SelectWaveFile,
  LoadShpbData, 
  SetWaveRange, 
  SaveSampleDetails, 
  SaveHopkinsonDetails,
  BaselineCorrection, 
  AutoBaselineCorrection,
  SetFilterConfig,
  ManulAlign,
  TimeAlign,
  StartCalculate,
  ExportData,
  GetLatestRelease,
  DownloadUpdate,
  CancelUpdateDownload,
  InstallUpdate,
  ListTests,
  NewTest,
  SelectTest,
  DeleteTest,
  RenameTest,
  GetAllTestResults,
  SaveProject,
  OpenProject,
  GetProjectInfo,
  RenameProject,
  QuitApp,
  CancelClose
} from '../../wailsjs/go/main/App';

import { EventsOn } from '../../wailsjs/runtime/runtime';

import MessageContainer from './MessageContainer.vue';
import HopkinsonModal from './HopkinsonModal.vue';
import SampleModal from './SampleModal.vue';
import About from './About.vue'; 


// --- 1. 全局状态 ---
// UI 状态
defineProps({ aboutVisible: Boolean });
const emit = defineEmits(['update:aboutVisible']);
const showSerialChooseModal = ref(false);
const showNewHopkinsonModal = ref(false);
const hasOpenedHopkinsonModal = ref(false);
const showNewSampleModal = ref(false);
const showUpdateModal = ref(false);

// 通用确认弹窗（替代系统 confirm）
const confirmState = reactive({
  visible: false,
  title: '请确认',
  message: '',
  confirmText: '确定',
  cancelText: '取消',
  danger: false,
});
let confirmResolver = null;

// 关闭确认弹窗（保存并退出 / 不保存 / 取消）
const closeState = reactive({ visible: false, saving: false });

const showConfirm = (options = {}) => new Promise((resolve) => {
  if (confirmResolver) {
    confirmResolver(false);
    confirmResolver = null;
  }
  confirmState.title = options.title || '请确认';
  confirmState.message = options.message || '';
  confirmState.confirmText = options.confirmText || '确定';
  confirmState.cancelText = options.cancelText || '取消';
  confirmState.danger = !!options.danger;
  confirmState.visible = true;
  confirmResolver = resolve;
});

const resolveConfirm = (value) => {
  confirmState.visible = false;
  if (confirmResolver) {
    confirmResolver(value);
    confirmResolver = null;
  }
};

// 图表状态
const chartRef = ref(null);
let myChart = null;
const currentTab = ref('原始波形');
const chartTabs = ref(['原始波形', '时域对齐', '计算结果']);

// 固定显示的读数标签（点击后固定在图表上）
const pinnedTip = ref(null);  // { axisText, rows: [{ name, color, x, y }], style }

// 时域对齐页签的计算起点竖线
const cropStartTime = ref(null);   // 起点时间坐标（s）
const cropLineLeft = ref(0);       // 竖线相对图表的像素位置
const cropLineTop = ref(0);        // 竖线顶部（限制在坐标系内）
const cropLineHeight = ref(0);     // 竖线高度（限制在坐标系内）
const cropPlacing = ref(false);    // 等待在图上点击放置
const cropDragging = ref(false);
let alignXRange = null;            // 当前对齐波形的 X 范围
let cropPlacedAt = 0;              // 最近一次放置时间，用于屏蔽同一次点击的固定读数

// 数据选择状态
const isCtrlPressed = ref(false);
const selectedType = ref('incident');
const range = reactive({ start: 0, end: 0 });

// 参数配置
const waveParams = reactive({ inc: 0, trans: 0 });
// 高频滤波参数：入射波与透射波分别设置
const incFilter = reactive({ type: 'none', cutoff: 100000 });
const transFilter = reactive({ type: 'none', cutoff: 100000 });
const alignMethod = ref("gb");
const alignOffsetParams = reactive({ inc: 0, trans: 0, ref: 0 });
const calcMethod = ref("incAndTrans");
const exportFormat = ref("csv");

// 计算与更新状态
const calculating = ref(false);
const progress = ref(0);
const latestInfo = ref({ version: '', url: '', currentVersion: '' });

// 文件状态
let incFilePath = '', transFilePath = '';
const incFileName = ref('');
const transFileName = ref('');

// 多测试会话
const tests = ref([]);                 // 测试列表摘要
const activeTestId = ref('');          // 当前测试 ID
const resultSelection = reactive({});  // 结果对照勾选：非当前测试 id -> bool
const testResults = reactive({});      // 各测试结果缓存：id -> CalculationResult
const renamingTestId = ref('');        // 正在重命名的测试 id
const renameValue = ref('');           // 重命名输入值

// 项目信息
const projectName = ref('');
const savedProjectName = ref('');
const renamingProject = ref(false);
const projectNameInput = ref('');

// 数据存储
const chartDataMap = reactive({
  '原始波形': {
    xlabel: '时间 (s)', ylabel: '振幅 (V)',
    curves: [{ name: '入射波', x: [], y: [], color: '#E53E3E' }, { name: '透射波', x: [], y: [], color: '#3182CE' }]
  },
  '时域对齐': {
    xlabel: '对齐时间 (s)', ylabel: '应变 (ε)',
    curves: [
      { name: '入射波', x: [], y: [], color: '#E53E3E' },
      { name: '反射波', x: [], y: [], color: '#38A169' },
      { name: '透射波', x: [], y: [], color: '#3182CE' },
      { name: '计算反射波', x: [], y: [], color: '#D69E2E' }
    ]
  },
  '计算结果': {
    xlabel: '应变 (ε)', ylabel: '应力 (σ/MPa)',
    curves: [
      { name: '工程应力-应变', x: [], y: [], color: '#D69E2E' },
      { name: '应力-时间', x: [], y: [], color: '#3182CE' },
      { name: '应变-时间', x: [], y: [], color: '#38A169' },
      { name: '应变率-时间', x: [], y: [], color: '#38A169' },
      { name: '真应力-真应变', x: [], y: [], color: '#E53E3E' }
    ]

  }
});

// --- 2. ECharts 核心逻辑 ---
const initChart = () => {
  myChart = echarts.init(chartRef.value);
  myChart.on('brushEnd', handleBrushEnd);
  myChart.on('click', handleChartClick);
  myChart.on('datazoom', syncCropLine);
  myChart.on('finished', syncCropLine);
  myChart.getZr().on('click', handleZrClick);
  showChart('原始波形');
};

const handleBrushEnd = (params) => {
  clearBrushArea();
  exitBrushMode();

  if (currentTab.value !== '原始波形') return;

  const area = params.areas[0];
  if (!area || !area.coordRange) return;

  range.start = area.coordRange[0];
  range.end = area.coordRange[1];
  showSerialChooseModal.value = true;
};

// 数值一律按完整浮点数显示，不使用科学计数法
const formatPlain = (value, fractionDigits = 12) => {
  const num = Number(value);
  if (!Number.isFinite(num)) return String(value);

  let text = Math.abs(num) < 1e21 ? num.toFixed(fractionDigits) : String(num);
  if (text.includes('.')) text = text.replace(/0+$/, '').replace(/\.$/, '');
  return text;
};

// 在序列数据中查找与目标 X 最接近的点
const findNearestPoint = (data, targetX) => {
  if (!Array.isArray(data) || data.length === 0) return null;

  let lo = 0;
  let hi = data.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    const px = data[mid][0];
    if (px === targetX) return data[mid];
    if (px < targetX) lo = mid + 1;
    else hi = mid - 1;
  }

  const candidates = [data[Math.min(lo, data.length - 1)], data[Math.max(hi, 0)]];
  let best = null;
  for (const point of candidates) {
    if (!point) continue;
    if (!best || Math.abs(point[0] - targetX) < Math.abs(best[0] - targetX)) best = point;
  }
  return best;
};

// 悬浮提示与固定标签互斥显示
const setTooltipVisible = (visible) => {
  if (!myChart) return;
  myChart.setOption({ tooltip: { show: visible } }, { lazyUpdate: true });
  if (!visible) myChart.dispatchAction({ type: 'hideTip' });
};

// 点击曲线：把当前光标处的多曲线读数固定下来
const handleChartClick = (params) => {
  // 放置计算起点时不要触发固定读数
  if (cropPlacing.value || Date.now() - cropPlacedAt < 100) return;
  if (!params || !Array.isArray(params.value)) return;

  const targetX = Number(params.value[0]);
  const option = myChart.getOption();
  const legendSelected = option.legend?.[0]?.selected || {};

  const rows = [];
  (option.series || []).forEach(s => {
    if (legendSelected[s.name] === false) return;
    const point = findNearestPoint(s.data, targetX);
    if (!point) return;
    rows.push({
      name: s.name,
      color: s.itemStyle?.color || s.lineStyle?.color || '#4e69b5',
      x: formatPlain(point[0]),
      y: formatPlain(point[1]),
    });
  });
  if (rows.length === 0) return;

  const px = params.event?.offsetX ?? 0;
  const py = params.event?.offsetY ?? 0;
  const rect = chartRef.value?.getBoundingClientRect();
  const boxWidth = 340;
  const boxHeight = 44 + rows.length * 24;

  let left = px + 16;
  let top = py - 14;
  if (rect) {
    if (left + boxWidth > rect.width - 10) left = Math.max(10, px - boxWidth - 16);
    if (top + boxHeight > rect.height - 10) top = Math.max(10, rect.height - boxHeight - 10);
    if (top < 10) top = 10;
  }

  pinnedTip.value = {
    axisText: `X = ${formatPlain(targetX)}`,
    rows,
    style: { left: `${left}px`, top: `${top}px` },
  };
  setTooltipVisible(false);
};

const closePinnedTip = () => {
  pinnedTip.value = null;
  setTooltipVisible(true);
};

// ---------- 时域对齐：计算起点竖线 ----------
const updateAlignXRange = () => {
  let min = Infinity;
  let max = -Infinity;
  chartDataMap['时域对齐'].curves.forEach(curve => {
    (curve.x || []).forEach(x => {
      if (!Number.isFinite(x)) return;
      if (x < min) min = x;
      if (x > max) max = x;
    });
  });
  alignXRange = min <= max ? { min, max } : null;
};

const syncCropLine = () => {
  if (!myChart) return;

  // 竖线与悬浮窗只覆盖绘图坐标系区域（不含标题与缩放条）
  const rect = myChart.getModel()?.getComponent('grid')?.coordinateSystem?.getRect?.();
  if (rect) {
    cropLineTop.value = rect.y;
    cropLineHeight.value = rect.height;
    gridBox.left = rect.x;
    gridBox.top = rect.y;
    gridBox.width = rect.width;
    gridBox.height = rect.height;
    gridBox.chartWidth = myChart.getWidth();
    gridBox.chartHeight = myChart.getHeight();
  }

  if (cropStartTime.value === null) return;
  const px = myChart.convertToPixel({ xAxisIndex: 0 }, cropStartTime.value);
  if (typeof px === 'number' && Number.isFinite(px)) cropLineLeft.value = px;
};

const resetCropStart = () => {
  cropStartTime.value = null;
  cropPlacing.value = false;
  cropDragging.value = false;
  cropLineLeft.value = 0;
  myChart?.getZr().setCursorStyle('default');
};

const toggleCropPlacing = () => {
  if (currentTab.value !== '时域对齐') return;
  cropPlacing.value = !cropPlacing.value;
  myChart?.getZr().setCursorStyle(cropPlacing.value ? 'crosshair' : 'default');
};

// 放置起点；返回 true 表示放置成功
const placeCropStart = (offsetX) => {
  if (!myChart || !alignXRange) {
    notify("请先完成时域对齐再放置计算起点", "warning");
    return false;
  }

  // 只按 X 方向像素换算时间（xAxis 的 finder 只能接收标量像素）
  const time = myChart.convertFromPixel({ xAxisIndex: 0 }, offsetX);
  if (!Number.isFinite(time) || time < alignXRange.min || time >= alignXRange.max) {
    notify("起点超出波形数据范围，请在该范围内重新放置", "warning");
    return false;
  }

  cropStartTime.value = time;
  cropPlacing.value = false;
  myChart.getZr().setCursorStyle('default');
  syncCropLine();
  notify(`计算起点已设置：${formatPlain(time)} s`, "success", 2000);
  return true;
};

// 图表空白区域也能响应放置（series 的 click 不含空白区）
const handleZrClick = (event) => {
  if (!cropPlacing.value) return;
  if (placeCropStart(event.offsetX)) {
    cropPlacedAt = Date.now();
  }
};

// 拖动竖线调整起点
const onCropDrag = (event) => {
  if (!cropDragging.value || !myChart || !chartRef.value || !alignXRange) return;

  const rect = chartRef.value.getBoundingClientRect();
  const px = event.clientX - rect.left;
  const time = myChart.convertFromPixel({ xAxisIndex: 0 }, px);
  if (!Number.isFinite(time)) return;

  cropStartTime.value = Math.min(Math.max(time, alignXRange.min), alignXRange.max);
  syncCropLine();
};

const stopCropDrag = () => {
  if (!cropDragging.value) return;
  cropDragging.value = false;
  window.removeEventListener('mousemove', onCropDrag);
  window.removeEventListener('mouseup', stopCropDrag);
};

const startCropDrag = (event) => {
  if (cropStartTime.value === null) return;
  event.preventDefault();
  cropDragging.value = true;
  window.addEventListener('mousemove', onCropDrag);
  window.addEventListener('mouseup', stopCropDrag);
};

const cropTimeLabel = computed(() => (
  cropStartTime.value === null ? '' : `${formatPlain(cropStartTime.value)} s`
));

// 结果对照配色
const resultOverlayColors = ['#9f7aea', '#ed8936', '#38b2ac', '#d53f8c', '#718096', '#dd6b20'];

// 图表左上角悬浮图例（仅显示，不控制显隐）
const chartLegend = ref([]);

// 绘图网格（坐标系）位置，悬浮面板都相对它定位
const gridBox = reactive({ left: 0, top: 0, width: 0, height: 0, chartWidth: 0, chartHeight: 0 });

// 左上角图例：贴网格左上角内侧
const floatingLegendStyle = computed(() => ({
  left: `${gridBox.left + 10}px`,
  top: `${gridBox.top + 8}px`,
}));

// 右下角对照栏：贴网格右下角内侧
const floatingCompareStyle = computed(() => ({
  right: `${Math.max(12, gridBox.chartWidth - (gridBox.left + gridBox.width) + 12)}px`,
  bottom: `${Math.max(12, gridBox.chartHeight - (gridBox.top + gridBox.height) + 12)}px`,
}));

// 各类曲线的显示开关：按钮控制整类曲线显隐
const tabCategories = {
  '原始波形': [
    { label: '入射波', match: '入射波' },
    { label: '透射波', match: '透射波' },
  ],
  '时域对齐': [
    { label: '入射波', match: '入射波' },
    { label: '反射波', match: '反射波' },
    { label: '透射波', match: '透射波' },
    { label: '计算反射波', match: '计算反射波' },
  ],
  '计算结果': [
    { label: '工程应力-应变', match: '工程应力-应变' },
    { label: '真应力-真应变', match: '真应力-真应变' },
    { label: '应力-时间', match: '应力-时间' },
    { label: '应变-时间', match: '应变-时间' },
    { label: '应变率-时间', match: '应变率-时间' },
  ],
};

// 计算结果的时间历程曲线默认关闭
const hiddenCategories = reactive({
  '计算结果::应力-时间': true,
  '计算结果::应变-时间': true,
  '计算结果::应变率-时间': true,
});

const isCategoryHidden = (tab, label) => !!hiddenCategories[`${tab}::${label}`];

const toggleCategory = (tab, label) => {
  const key = `${tab}::${label}`;
  if (hiddenCategories[key]) delete hiddenCategories[key];
  else hiddenCategories[key] = true;
  if (currentTab.value === tab) showChart(tab);
};

const currentCategories = computed(() => tabCategories[currentTab.value] || []);

// 判断某条曲线是否属于被关闭的类别
const isCurveHidden = (tab, name) => (tabCategories[tab] || []).some(cat => {
  const hit = tab === '计算结果' ? name.includes(cat.match) : name === cat.match;
  return hit && isCategoryHidden(tab, cat.label);
});

// 按页签组装曲线；计算结果页签叠加勾选的其他测试结果
const buildChartCurves = (tabName) => {
  const base = chartDataMap[tabName]?.curves || [];
  if (tabName !== '计算结果') {
    return base.filter(c => !isCurveHidden(tabName, c.name));
  }

  const activeId = activeTestId.value;
  const comparing = tests.value.some(t => t.id !== activeId && resultSelection[t.id]);
  if (!comparing) return base.filter(c => !isCurveHidden(tabName, c.name));

  const curves = [];
  let colorIndex = 0;
  const push = (testName, label, x, y, color, lineType) => {
    if (!x || !x.length) return;
    curves.push({ name: `${testName} · ${label}`, x, y, color, lineType });
  };

  tests.value.forEach(t => {
    if (t.id !== activeId && !resultSelection[t.id]) return;
    // 每个测试使用一种颜色，线型区分曲线类别
    const color = resultOverlayColors[colorIndex++ % resultOverlayColors.length];
    if (t.id === activeId) {
      push(t.name, '工程应力-应变', base[0].x, base[0].y, color, 'solid');
      push(t.name, '真应力-真应变', base[4].x, base[4].y, color, 'dashed');
      push(t.name, '应力-时间', base[1].x, base[1].y, color, 'solid');
      push(t.name, '应变-时间', base[2].x, base[2].y, color, 'dashed');
      push(t.name, '应变率-时间', base[3].x, base[3].y, color, 'dotted');
      return;
    }
    const result = testResults[t.id];
    if (!result) return;
    push(t.name, '工程应力-应变', result.stress_strain?.X, result.stress_strain?.Y, color, 'solid');
    push(t.name, '真应力-真应变', result.true_stress_strain?.X, result.true_stress_strain?.Y, color, 'dashed');
    push(t.name, '应力-时间', result.stress_time?.X, result.stress_time?.Y, color, 'solid');
    push(t.name, '应变-时间', result.strain_time?.X, result.strain_time?.Y, color, 'dashed');
    push(t.name, '应变率-时间', result.strain_rate_time?.X, result.strain_rate_time?.Y, color, 'dotted');
  });

  return curves.filter(c => !isCurveHidden(tabName, c.name));
};

const showChart = async (tabName) => {
  currentTab.value = tabName;
  pinnedTip.value = null;

  // 框选仅用于原始波形的区间标记，切到其他页签时退出框选模式
  if (myChart && tabName !== '原始波形') {
    isCtrlPressed.value = false;
    clearBrushArea();
    exitBrushMode();
  }

  const config = chartDataMap[tabName];
  if (!config || !myChart) return;

  if (tabName === '时域对齐') {
    updateAlignXRange();
  } else {
    cropPlacing.value = false;
    myChart.getZr().setCursorStyle('default');
  }

  const MAX_POINTS = 50000;
  const curves = buildChartCurves(tabName);
  const series = curves.map(curve => {
    let rawX = curve.x || [], rawY = curve.y || [];
    const displayY = rawY.map(y => getDisplayY(tabName, curve.name, y));
    // const shouldNormalize = tabName === '时域对齐';
    const shouldNormalize = false;
    const minY = shouldNormalize ? Math.min(...displayY) : 0;
    const maxY = shouldNormalize ? Math.max(...displayY) : 0;
    const yRange = maxY - minY;
    let sampledData = [];
    
    if (rawX.length > MAX_POINTS) {
      const step = Math.floor(rawX.length / MAX_POINTS);
      for (let i = 0; i < rawX.length; i += step) {
        const y = shouldNormalize ? normalizeDisplayY(displayY[i], minY, yRange) : displayY[i];
        sampledData.push([rawX[i], y]);
      }
    } else {
      sampledData = rawX.map((x, i) => {
        const y = shouldNormalize ? normalizeDisplayY(displayY[i], minY, yRange) : displayY[i];
        return [x, y];
      });
    }

    return {
      name: curve.name, type: 'line',
      symbol: 'circle', showSymbol: false, symbolSize: 8,
      sampling: 'lttb', large: true, smooth: false,
      itemStyle: { color: curve.color },
      lineStyle: { color: curve.color, width: 2, type: curve.lineType || 'solid' },
      emphasis: {
        itemStyle: { color: curve.color, borderColor: curve.color, borderWidth: 3 },
        lineStyle: { width: 2 },
      },
      data: sampledData
    };
  });

  const emptyAxisRange = series.some(({ data }) => data.length > 0) ? {} : { min: 0, max: 1 };

  // 悬浮图例只展示当前实际绘制的曲线
  chartLegend.value = series.map(s => ({
    name: s.name,
    color: s.itemStyle?.color || '#4e69b5',
  }));

  myChart.setOption({
    title: {
      text: tabName,
      left: 'center',
      top: 12,
      textStyle: { fontSize: 13, fontWeight: 600, color: '#6b7788' }
    },
    animation: false,
    tooltip: {
      trigger: 'axis',
      confine: true,
      backgroundColor: '#ffffff',
      borderColor: '#d9e2f1',
      borderWidth: 1,
      padding: 0,
      textStyle: { color: '#1e2740', fontSize: 12 },
      extraCssText: 'border-left: 3px solid #4e69b5; border-radius: 4px; box-shadow: 0 8px 22px rgba(30, 39, 64, 0.16); overflow: hidden;',
      axisPointer: {
        type: 'cross',
        label: { backgroundColor: '#4e69b5', color: '#ffffff', fontSize: 11, borderRadius: 2, padding: [3, 5] }
      },
      formatter: function(params) {
        if (!params || params.length === 0) return '';

        const axisText = formatPlain(params[0].axisValue ?? params[0].axisValueLabel ?? '');
        const codeStyle = 'padding:0 5px;border-radius:3px;background:#eef4fe;border:1px solid #dce7f6;'
          + 'color:#3f579c;font-family:Consolas,monospace;font-size:11.5px;user-select:all;cursor:text';
        const keyStyle = 'font-size:10.5px;color:#8b98b4;letter-spacing:.04em';

        let html = '<div style="min-width:212px;text-align:left;font-size:12px;line-height:1.5;color:#1e2740">';
        html += '<div style="padding:6px 10px;background:linear-gradient(90deg,#eaf1fc,#f7faff);'
          + 'border-bottom:1px solid #e7edf7;font-family:Consolas,monospace;font-size:11px;color:#4d5b78">';
        html += `光标 X = ${axisText}`;
        html += '</div>';
        html += '<div style="padding:6px 10px 8px">';

        params.forEach(p => {
          if (!p.value || !Array.isArray(p.value)) return;
          const xVal = formatPlain(p.value[0]);
          const yVal = formatPlain(p.value[1]);
          html += '<div style="display:flex;align-items:center;gap:6px;padding:2px 0;white-space:nowrap">';
          html += `<span style="display:inline-block;width:7px;height:7px;border-radius:50%;background:${p.color};flex-shrink:0"></span>`;
          html += `<span style="font-weight:600;flex-shrink:0">${p.seriesName}</span>`;
          html += '<span style="margin-left:auto;display:flex;align-items:center;gap:5px;padding-left:12px">';
          html += `<span style="${keyStyle}">X</span><code style="${codeStyle}">${xVal}</code>`;
          html += `<span style="${keyStyle}">Y</span><code style="${codeStyle}">${yVal}</code>`;
          html += '</span></div>';
        });

        html += '</div></div>';
        return html;
      }
    },
    toolbox:{
      show: true,
      feature: {
        saveAsImage: { title: '保存为图片' }
      },
      right: 28,
      top: 14,
      iconStyle: { borderColor: '#aab3c0' }
    },
    legend: { show: false },
    grid: { top: '15%', left: '10%', right: '10%', bottom: '15%', containLabel: true },
    xAxis: { type: 'value', name: config.xlabel, nameLocation: 'middle', nameGap: 30, ...emptyAxisRange },
    yAxis: { type: 'value', name: config.ylabel, ...emptyAxisRange },
    brush: { toolbox: ['lineX'], xAxisIndex: 0, brushMode: 'single', brushStyle: {
                            borderWidth: 1,                    // 边框宽度
                            borderColor: 'rgba(255, 0, 0, 0.8)', // 边框颜色 (示例：鲜红色)
                            color: 'rgba(255, 0, 0, 0.3)'       // 选区填充色 (示例：半透明红色)
                        }},
    dataZoom: [
      { type: 'inside', zoomOnMouseWheel: true, moveOnMouseMove: 'shift' },
      { type: 'slider', bottom: 40, height: 20 }
    ],
    series
  }, true);
  myChart.resize();
  syncCropLine();
};

const getDisplayY = (tabName, curveName, y) => {
  if (tabName === '时域对齐' && (curveName === '反射波' || curveName === '计算反射波')) {
    return -y;
  }
  return y;
};

const normalizeDisplayY = (y, minY, yRange) => {
  if (!Number.isFinite(y) || !Number.isFinite(minY) || !Number.isFinite(yRange) || yRange === 0) {
    return 0;
  }
  return (y - minY) / yRange;
};

// --- 3. 文件加载与后端通信 ---

const selectWaveFile = async (type) => {
  const wave = type === 'inc' ? '入射波' : '透射波';
  try {
    const path = await SelectWaveFile(`选择${wave}文件`);
    if (!path) return;
    const name = path.split(/[\\/]/).pop();
    if (type === 'inc') {
      incFilePath = path;
      incFileName.value = name;
    } else {
      transFilePath = path;
      transFileName.value = name;
    }
  } catch (err) {
    notify(`选择${wave}文件失败: ${err}`, 'error');
  }
};

const loadData = async () => {
  if (!incFilePath || !transFilePath) return notify("请选择两个波形文件", "warning");
  try {
    const result = await LoadShpbData(incFilePath, transFilePath);
    if (result.success) {
      chartDataMap['原始波形'].curves[0].x = result.incWave.X;
      chartDataMap['原始波形'].curves[0].y = result.incWave.Y;
      chartDataMap['原始波形'].curves[1].x = result.transWave.X;
      chartDataMap['原始波形'].curves[1].y = result.transWave.Y;

      resetCropStart();
      if (testResults[activeTestId.value]) delete testResults[activeTestId.value];
      await refreshTests();
      showChart('原始波形');
    }
    notify(result.message, result.success ? "success" : "error");
  } catch (err) { notify("加载失败", "error"); }
};

// 一键调换入射波 / 透射波文件位置，并重新加载
const swapWaveFiles = async () => {
  if (!incFilePath || !transFilePath) return;

  [incFilePath, transFilePath] = [transFilePath, incFilePath];
  [incFileName.value, transFileName.value] = [transFileName.value, incFileName.value];

  notify("已调换入射波与透射波文件，正在重新加载", "info", 2000);
  await loadData();
};

// ---------- 多测试会话 ----------
const activeTestName = computed(() => (
  tests.value.find(t => t.id === activeTestId.value)?.name || ''
));

const refreshTests = async () => {
  try {
    const list = await ListTests();
    tests.value = list;
    if (!list.some(t => t.id === activeTestId.value)) {
      activeTestId.value = list.length ? list[0].id : '';
    }
    Object.keys(resultSelection).forEach(id => {
      if (!list.some(t => t.id === id)) delete resultSelection[id];
    });
  } catch (err) {
    console.error('获取测试列表失败', err);
  }
};

// 样品摘要：编号 样品名（材质）
const sampleSummary = ref('');
const barSummary = ref('');

const formatSampleSummary = (data) => {
  if (!data) return '';
  const number = String(data.Number ?? '').trim();
  const name = String(data.Name ?? '').trim();
  const material = String(data.Material ?? '').trim();
  const namePart = material ? `${name}（${material}）` : name;
  return [number, namePart].filter(Boolean).join(' ');
};

// 杆摘要：杆型号（压杆/拉杆）
const formatBarSummary = (data) => {
  if (!data) return '';
  const type = String(data.Type ?? '').trim();
  const mode = data.Mode === 'stretch' ? '拉杆' : '压杆';
  return type ? `${type}（${mode}）` : '';
};

// 把后端返回的计算结果写入计算结果页签
const applyResultToChart = (result) => {
  const curves = chartDataMap['计算结果'].curves;
  const hasResult = result && result.stress_strain && result.stress_strain.X && result.stress_strain.X.length > 0;
  if (!hasResult) {
    curves.forEach(c => { c.x = []; c.y = []; });
    return;
  }
  curves[0].x = result.stress_strain.X;
  curves[0].y = result.stress_strain.Y;
  curves[1].x = result.stress_time.X;
  curves[1].y = result.stress_time.Y;
  curves[2].x = result.strain_time.X;
  curves[2].y = result.strain_time.Y;
  curves[3].x = result.strain_rate_time.X;
  curves[3].y = result.strain_rate_time.Y;
  curves[4].x = result.true_stress_strain.X;
  curves[4].y = result.true_stress_strain.Y;
};

// 将某个测试的完整状态回填到界面
const applyTestState = (state) => {
  if (!state || !state.info) return;
  const info = state.info;
  activeTestId.value = info.id;

  incFilePath = info.incPath || '';
  transFilePath = info.transPath || '';
  incFileName.value = info.incFileName || '';
  transFileName.value = info.transFileName || '';

  waveParams.inc = info.offsetInc ?? 0;
  waveParams.trans = info.offsetTrans ?? 0;

  incFilter.type = info.incFilter?.Type || 'none';
  incFilter.cutoff = info.incFilter?.Cutoff || 100000;
  transFilter.type = info.transFilter?.Type || 'none';
  transFilter.cutoff = info.transFilter?.Cutoff || 100000;

  alignMethod.value = info.alignType || 'gb';
  calcMethod.value = info.calcType || 'incAndTrans';
  alignOffsetParams.inc = info.manualOffsets?.inc ?? 0;
  alignOffsetParams.ref = info.manualOffsets?.ref ?? 0;
  alignOffsetParams.trans = info.manualOffsets?.trans ?? 0;

  cropStartTime.value = info.calculateStartTime > 0 ? info.calculateStartTime : null;

  chartDataMap['原始波形'].curves[0].x = state.incWave?.X || [];
  chartDataMap['原始波形'].curves[0].y = state.incWave?.Y || [];
  chartDataMap['原始波形'].curves[1].x = state.transWave?.X || [];
  chartDataMap['原始波形'].curves[1].y = state.transWave?.Y || [];

  const alignCurves = chartDataMap['时域对齐'].curves;
  alignCurves.forEach(c => { c.x = []; c.y = []; });
  if (state.hasAligned && Array.isArray(state.alignedWaves)) {
    state.alignedWaves.forEach((wave, index) => {
      if (alignCurves[index] && wave) {
        alignCurves[index].x = wave.X || [];
        alignCurves[index].y = wave.Y || [];
      }
    });
  }

  applyResultToChart(state.result);
  sampleSummary.value = formatSampleSummary(info.sample);
  barSummary.value = formatBarSummary(info.hopkinson);

  showChart(currentTab.value);
  syncCropLine();
};

const selectTest = async (id) => {
  if (!id || id === activeTestId.value) return;
  try {
    const state = await SelectTest(id);
    applyTestState(state);
  } catch (err) {
    notify('切换测试失败', 'error');
  }
};

// ---------- 项目名称 ----------
const loadProjectInfo = async () => {
  try {
    const info = await GetProjectInfo();
    projectName.value = info.name || '';
    savedProjectName.value = projectName.value;
  } catch (err) {
    console.error('获取项目信息失败', err);
  }
};

const commitProjectName = async () => {
  if (!renamingProject.value) return;
  const name = projectNameInput.value.trim();
  renamingProject.value = false;
  if (!name || name === savedProjectName.value) {
    projectNameInput.value = '';
    return;
  }
  try {
    const info = await RenameProject(name);
    projectName.value = info.name;
    savedProjectName.value = info.name;
    notify(`项目名称已修改为「${info.name}」`, 'success', 2000);
  } catch (err) {
    notify('修改项目名称失败', 'error');
  }
};

const startRenameProject = () => {
  projectNameInput.value = projectName.value;
  renamingProject.value = true;
};

const cancelProjectName = () => {
  projectNameInput.value = '';
  renamingProject.value = false;
};

const newTest = async () => {
  try {
    const state = await NewTest();
    await refreshTests();
    applyTestState(state);
    notify(`已新建「${state.info.name}」，可导入该测试的入射/透射波`, 'success', 3000);
  } catch (err) {
    notify('新建测试失败', 'error');
  }
};

// ---------- 测试重命名 ----------
const startRename = (t) => {
  renamingTestId.value = t.id;
  renameValue.value = t.name;
};

const cancelRename = () => {
  renamingTestId.value = '';
  renameValue.value = '';
};

const commitRename = async (t) => {
  if (renamingTestId.value !== t.id) return;
  const name = renameValue.value.trim();
  renamingTestId.value = '';
  renameValue.value = '';
  if (!name || name === t.name) return;
  try {
    tests.value = await RenameTest(t.id, name);
    if (currentTab.value === '计算结果') showChart('计算结果');
    notify(`已重命名为「${name}」`, 'success', 2000);
  } catch (err) {
    notify('重命名失败', 'error');
  }
};

const deleteTest = async (id) => {
  const target = tests.value.find(t => t.id === id);
  if (!target) return;
  const ok = await showConfirm({
    title: '删除测试',
    message: `确定删除「${target.name}」？该测试的数据与计算结果将从项目中移除，磁盘上的波形文件不会被删除。`,
    confirmText: '删除',
    danger: true,
  });
  if (!ok) return;
  try {
    const list = await DeleteTest(id);
    tests.value = list;
    if (testResults[id]) delete testResults[id];
    if (resultSelection[id]) delete resultSelection[id];
    if (!list.length) {
      activeTestId.value = '';
      return;
    }
    const state = await SelectTest(list.some(t => t.id === activeTestId.value) ? activeTestId.value : list[0].id);
    applyTestState(state);
    notify('测试已删除', 'info', 2000);
  } catch (err) {
    notify('删除测试失败', 'error');
  }
};

// 结果对照：勾选其他测试，把其计算结果叠加到同一图表
const toggleResultTest = async (id, checked) => {
  resultSelection[id] = checked;
  if (checked && !testResults[id]) {
    try {
      const all = await GetAllTestResults();
      Object.keys(all).forEach(key => { testResults[key] = all[key]; });
    } catch (err) {
      console.error('获取测试结果失败', err);
    }
  }
  if (currentTab.value === '计算结果') showChart('计算结果');
};

// 保存项目：全部测试的原始数据与参数写入一个 .hproj 文件
const saveProject = async () => {
  try {
    const result = await SaveProject();
    if (result === 'cancelled') return;
    if (result.startsWith('error')) {
      notify(result, 'error');
      return;
    }
    notify('项目已保存至: ' + result, 'success', 4000);
  } catch (err) {
    notify('保存项目异常', 'error');
  }
};

// 后端收到关闭请求（存在未保存修改）时弹出自定义确认框
const handleCloseRequest = () => {
  closeState.saving = false;
  closeState.visible = true;
};

// 关闭确认：save 保存并退出 / discard 不保存退出 / cancel 取消关闭
const resolveClose = async (action) => {
  if (closeState.saving) return;
  if (action === 'save') {
    closeState.saving = true;
    try {
      const result = await SaveProject();
      if (result === 'cancelled') {
        closeState.saving = false;
        closeState.visible = false;
        await CancelClose();
        return;
      }
      if (result.startsWith('error')) {
        closeState.saving = false;
        notify(result, 'error');
        return;
      }
      closeState.visible = false;
      await QuitApp();
    } catch (err) {
      closeState.saving = false;
      notify('保存项目异常', 'error');
    }
    return;
  }
  closeState.visible = false;
  if (action === 'discard') {
    await QuitApp();
  } else {
    await CancelClose();
  }
};

// 打开项目：恢复全部测试
const openProject = async () => {
  try {
    const result = await OpenProject();
    if (!result.success) {
      if (result.message === 'cancelled') return;
      notify(result.message || '打开项目失败', 'error');
      return;
    }

    tests.value = result.tests.map(t => t.info);
    Object.keys(resultSelection).forEach(key => delete resultSelection[key]);
    Object.keys(testResults).forEach(key => delete testResults[key]);
    result.tests.forEach(t => { testResults[t.info.id] = t.result; });

    const active = result.tests.find(t => t.info.id === result.activeTestId) || result.tests[0];
    applyTestState(active);
    await loadProjectInfo();
    notify('项目已打开', 'success');
  } catch (err) {
    notify('打开项目异常', 'error');
  }
};

const confirmRange = async () => {
  try {
    const result = await SetWaveRange(selectedType.value, range.start, range.end);
    if (result.success) {
      const idxMap = { incident: 0, reflected: 1, transmitted: 2 };
      const curveIdx = idxMap[selectedType.value];
      chartDataMap['时域对齐'].curves[curveIdx].x = result.Wave.X;
      chartDataMap['时域对齐'].curves[curveIdx].y = result.Wave.Y;
    }
    notify(result.message, result.success ? "success" : "error");
    showSerialChooseModal.value = false;
    myChart.dispatchAction({ type: 'brush', areas: [] });

    if (selectedType.value==="incident"){
        selectedType.value="reflected";
    }else if (selectedType.value==="reflected"){
        selectedType.value="transmitted";
    }else{
        selectedType.value="incident";
    }
  } catch (err) { notify("传递失败", "error"); }
};


//新建样品和杆信息
const openHopkinsonModal = () => {
  hasOpenedHopkinsonModal.value = true;
  showNewHopkinsonModal.value = true;
};

const handleSampleSave = async(data) => { 
  const result = await SaveSampleDetails(toRaw(data));
  if (result) {
    sampleSummary.value = formatSampleSummary(data);
  }
};

const handleBarSave = async(data) => {
  const result = await SaveHopkinsonDetails(toRaw(data));

  if (result) {
    barSummary.value = formatBarSummary(data);
  }

};


//数据调整
const syncWaveParams = async () => { 
  const data = toRaw(waveParams);
  const result = await BaselineCorrection(data);

  if (result.Success) {
    const curveIndex = result.WaveType === "inc" ? 0 : 1;

    // 💡 关键修改点 1：使用解构赋值确保响应式触发
    chartDataMap['原始波形'].curves[curveIndex] = {
      ...chartDataMap['原始波形'].curves[curveIndex],
      x: [...result.Wave.X],
      y: [...result.Wave.Y]
    };

    showChart('原始波形');
  }
  notify(result.Message, result.Success ? "success" : "error");
};

// 自动基线调整：后端取两路曲线前 100 点均值作为基线扣除
const autoBaseline = async () => {
  try {
    const result = await AutoBaselineCorrection();
    if (result.Success) {
      chartDataMap['原始波形'].curves[0] = {
        ...chartDataMap['原始波形'].curves[0],
        x: [...result.IncWave.X],
        y: [...result.IncWave.Y]
      };
      chartDataMap['原始波形'].curves[1] = {
        ...chartDataMap['原始波形'].curves[1],
        x: [...result.TransWave.X],
        y: [...result.TransWave.Y]
      };

      waveParams.inc = Number(result.IncOffset.toFixed(6));
      waveParams.trans = Number(result.TransOffset.toFixed(6));

      showChart('原始波形');
    }
    notify(result.Message, result.Success ? "success" : "error");
  } catch (err) {
    notify("自动基线调整失败: " + err, "error");
  }
};

// 应用高频滤波（入射波与透射波各自独立）
const applyFilter = async (channel) => {
  const cfg = channel === 'inc' ? incFilter : transFilter;
  if (cfg.type !== 'none' && (!cfg.cutoff || cfg.cutoff <= 0)) {
    notify("请输入有效的高频截止频率", "warning");
    return;
  }

  const result = await SetFilterConfig(channel, cfg.type, cfg.cutoff);
  if (result.Success) {
    const curveIndex = channel === 'inc' ? 0 : 1;
    chartDataMap['原始波形'].curves[curveIndex] = {
      ...chartDataMap['原始波形'].curves[curveIndex],
      x: [...result.Wave.X],
      y: [...result.Wave.Y]
    };
    showChart('原始波形');
  }
  notify(result.Message, result.Success ? "success" : "error");
};

const syncAlignOffset = async () => { 
  const data = toRaw(alignOffsetParams);
  const result = await ManulAlign(data);
  alignOffsetParams.inc=0;
  alignOffsetParams.trans=0
  alignOffsetParams.ref=0;

  if (result.Success) {
    const targetChart = chartDataMap['时域对齐'];

    result.Waves.forEach((wave, index) => {
      if (targetChart.curves[index]) {
        targetChart.curves[index] = {
          ...targetChart.curves[index],
          x: wave.X,
          y: wave.Y
        };
      }
    });

    resetCropStart();
    showChart('时域对齐');
    notify(result.Message, "success");
  } else {
    notify(result.Message, "error");
  }
};


const handleAlign = async () => {
  try {
    const result = await TimeAlign(alignMethod.value);

    if (result.Success) {
      const targetChart = chartDataMap['时域对齐'];

      result.Waves.forEach((wave, index) => {
        if (targetChart.curves[index]) {
          targetChart.curves[index] = {
            ...targetChart.curves[index],
            x: wave.X,
            y: wave.Y
          };
        }
      });

      resetCropStart();
      await refreshTests();
      showChart('时域对齐');
      notify(result.Message, "success");
    } else {
      notify(result.Message, "error");
    }
  } catch (err) {
    notify("通信异常: " + err, "error");
  }
};

const startCalculation = async () => { 
  try {

    const result = await StartCalculate(calcMethod.value, cropStartTime.value ?? 0);

    if (result && result.stress_strain) {
      applyResultToChart(result);
      testResults[activeTestId.value] = result;
      await refreshTests();
      showChart('计算结果');
      
      notify("计算完成", "success");
    } else {
      notify("计算失败：返回数据为空", "error");
    }
  } catch (err) {
    console.error(err);
    notify("计算过程发生异常", "error");
  }
};

//保存

const exportResults = async () => {
  try {
    const result = await ExportData(exportFormat.value);

    if (!result || !result.success) {
      if (result && result.message === 'cancelled') return;
      notify((result && result.message) || '导出失败', 'error');
      return;
    }
    notify('导出完成: ' + result.path, 'success', 5000);
  } catch (err) {
    notify('导出异常', 'error');
  }
};

// --- 4. 图表交互 ---
const enterBrushMode = () => {
  myChart.dispatchAction({ type: 'takeGlobalCursor', key: 'brush', brushOption: { brushType: 'lineX' } });
};

const clearBrushArea = () => {
  myChart.dispatchAction({ type: 'brush', areas: [] });
};

const exitBrushMode = () => {
  myChart.dispatchAction({ type: 'takeGlobalCursor', key: 'brush', brushOption: { brushType: false } });
};


window.addEventListener('keydown', (e) => {
  if (e.key === 'Control' && !isCtrlPressed.value && myChart) {
    isCtrlPressed.value = true;
    // 仅原始波形页签支持 Ctrl + 拖拽框选
    if (currentTab.value === '原始波形') enterBrushMode();
  }
});

window.addEventListener('keyup', (e) => {
  if (e.key === 'Control' && isCtrlPressed.value && myChart) {
    isCtrlPressed.value = false;
    exitBrushMode();
  }
});

// --- 5. 更新检查与下载 ---
const downloadSources = [
  { key: 'ghproxy', label: 'gh-proxy.com（首选）', prefix: 'https://gh-proxy.com/' },
  { key: 'kdns', label: 'xsadwsd.kdns.fr', prefix: 'https://xsadwsd.kdns.fr/' },
  { key: 'ednovas', label: 'github.ednovas.xyz', prefix: 'https://github.ednovas.xyz/' },
  { key: 'tvv', label: 'tvv.tw', prefix: 'https://tvv.tw/' },
  { key: 'imciel', label: 'ghproxy.imciel.com', prefix: 'https://ghproxy.imciel.com/' },
  { key: 'fastgit', label: 'fastgit.cc', prefix: 'https://fastgit.cc/' },
  { key: 'github', label: 'GitHub 直连', prefix: '' },
];
const selectedSource = ref('ghproxy');
const updateState = ref('idle'); // idle / downloading / ready / installing
const downloadPercent = ref(0);
const downloadReceived = ref(0);
const downloadTotal = ref(0);
const installerPath = ref('');
const cancelRequested = ref(false);
let offUpdateProgress = null;
let offCloseRequest = null;

const formatBytes = (bytes) => {
  if (!bytes || bytes <= 0) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB'];
  const i = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
  return (bytes / Math.pow(1024, i)).toFixed(i === 0 ? 0 : 1) + ' ' + units[i];
};

const checkUpdate = async () => {
  try {
    const res = await GetLatestRelease();
    if (res && res.latestVersion) {
      latestInfo.value = {
        version: res.latestVersion,
        url: res.downloadUrl,
        currentVersion: res.currentVersion
      };
      showUpdateModal.value = true;
    }
  } catch (e) {
    console.error("检查更新失败", e);
  }
};

const doDownload = async () => {
  if (updateState.value === 'downloading') return;
  const source = downloadSources.find((s) => s.key === selectedSource.value);
  if (!source || !latestInfo.value.url) return;
  const url = source.prefix ? source.prefix + latestInfo.value.url : latestInfo.value.url;

  showUpdateModal.value = false;
  updateState.value = 'downloading';
  downloadPercent.value = 0;
  downloadReceived.value = 0;
  downloadTotal.value = 0;
  cancelRequested.value = false;

  try {
    const path = await DownloadUpdate(url);
    installerPath.value = path;
    updateState.value = 'ready';
  } catch (e) {
    updateState.value = 'idle';
    showUpdateModal.value = true;
    if (cancelRequested.value) {
      cancelRequested.value = false;
      return;
    }
    console.error('更新包下载失败:', e);
    notify('更新包下载失败，建议切换下载源后重试', 'error', 5000);
  }
};

const cancelDownload = async () => {
  if (updateState.value !== 'downloading') return;
  cancelRequested.value = true;
  try {
    await CancelUpdateDownload();
  } catch (e) {
    console.error('取消下载失败:', e);
  }
};

const installNow = async () => {
  if (!installerPath.value || updateState.value === 'installing') return;
  updateState.value = 'installing';
  try {
    await InstallUpdate(installerPath.value);
  } catch (e) {
    updateState.value = 'ready';
    console.error('启动安装包失败:', e);
    notify('启动安装包失败，请稍后重试', 'error', 5000);
  }
};

// --- 6. 生命周期 ---
onMounted(async () => {
  initChart();
  window.addEventListener('resize', () => {
    myChart?.resize();
    syncCropLine();
  });
  offUpdateProgress = EventsOn('update:progress', (p) => {
    if (!p) return;
    downloadReceived.value = p.received || 0;
    downloadTotal.value = p.total || 0;
    downloadPercent.value = typeof p.percent === 'number' && p.percent >= 0 ? Math.min(p.percent, 100) : 0;
  });
  offCloseRequest = EventsOn('app:request-close', handleCloseRequest);
  InitSignalProcessor();
  await refreshTests();
  await loadProjectInfo();
  await checkUpdate();
});

onUnmounted(() => {
  if (offUpdateProgress) offUpdateProgress();
  if (offCloseRequest) offCloseRequest();
});

// 消息通知
const msgBoxRef = ref(null);
const notify = (content, type = 'info', duration = 3000) => msgBoxRef.value?.addMessage(content, type, duration);
provide('globalNotify', notify);

</script>

<template>
  <MessageContainer ref="msgBoxRef" />
  <About :model-value="aboutVisible" @update:model-value="emit('update:aboutVisible', $event)" />

  <div class="decoder-content">
    <!-- 左侧：数据源与试件信息 -->
    <aside class="sidebar left-sidebar">
      <div class="sidebar-content">
        <section class="panel-block">
          <header class="panel-head">
            <span class="panel-title">项目管理</span>
            <span class="panel-meta">PROJECT</span>
          </header>
          <div class="panel-body">
            <div class="project-name-row">
              <span class="project-name-label">项目名称</span>
              <input
                v-if="renamingProject"
                v-model="projectNameInput"
                class="project-name-input"
                spellcheck="false"
                autofocus
                @focus="$event.target.select()"
                @keyup.enter="commitProjectName"
                @keyup.esc="cancelProjectName"
                @blur="commitProjectName"
              />
              <template v-else>
                <span class="project-name-text" :title="projectName || '未命名项目'">{{ projectName || '未命名项目' }}</span>
                <button
                  type="button"
                  class="project-edit"
                  title="修改项目名称"
                  @click="startRenameProject"
                >✎</button>
              </template>
            </div>
            <div class="project-actions">
              <button type="button" class="btn-side" @click="openProject">打开项目</button>
              <button type="button" class="btn-side" @click="saveProject">保存项目</button>
            </div>
          </div>
        </section>

        <section class="panel-block">
          <header class="panel-head">
            <span class="panel-title">测试信息</span>
            <span class="panel-meta">{{ tests.length }}</span>
          </header>
          <div class="panel-body">
            <div class="test-group">
              <div class="test-group-head">
                <span class="group-caption">测试列表</span>
                <button type="button" class="link-btn test-add-btn" @click="newTest">＋ 新建测试</button>
              </div>
              <ul v-if="tests.length > 1" class="test-list">
              <li
                v-for="t in tests"
                :key="t.id"
                class="test-item"
                :class="{ active: t.id === activeTestId }"
                @click="selectTest(t.id)"
              >
                <input
                  v-if="renamingTestId === t.id"
                  v-model="renameValue"
                  class="test-rename-input"
                  autofocus
                  @click.stop
                  @focus="$event.target.select()"
                  @keyup.enter="commitRename(t)"
                  @keyup.esc="cancelRename"
                  @blur="commitRename(t)"
                />
                <template v-else>
                  <span class="test-name" title="双击可重命名" @dblclick.stop="startRename(t)">{{ t.name }}</span>
                  <span v-if="t.hasResult" class="test-tag">已算</span>
                  <span v-else-if="t.hasData" class="test-tag data">有数据</span>
                  <button
                    type="button"
                    class="test-edit"
                    title="重命名该测试"
                    @click.stop="startRename(t)"
                  >✎</button>
                  <button
                    type="button"
                    class="test-del"
                    title="从项目中删除该测试"
                    @click.stop="deleteTest(t.id)"
                  >×</button>
                </template>
              </li>
            </ul>
            </div>

            <div class="test-file-block">
              <div class="test-file-head">
                <span class="group-caption">当前测试数据</span>
                <span v-if="tests.length > 1" class="test-file-name" :title="activeTestName">{{ activeTestName || '—' }}</span>
              </div>
              <div class="file-rows">
                <div class="file-stack">
                  <button type="button" class="file-row" :class="{ empty: !incFileName }" @click="selectWaveFile('inc')">
                    <span class="file-role">入射杆</span>
                    <span class="file-name">{{ incFileName || '未选择文件' }}</span>
                  </button>
                  <button type="button" class="file-row" :class="{ empty: !transFileName }" @click="selectWaveFile('trans')">
                    <span class="file-role trans">透射杆</span>
                    <span class="file-name">{{ transFileName || '未选择文件' }}</span>
                  </button>
                </div>
                <button
                  type="button"
                  class="swap-btn"
                  title="调换入射波与透射波文件并重新加载"
                  :disabled="!incFileName || !transFileName"
                  @click="swapWaveFiles"
                >
                  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M8 20V6" />
                    <path d="M5 9l3-3 3 3" />
                    <path d="M16 4v14" />
                    <path d="M13 15l3 3 3-3" />
                  </svg>
                </button>
              </div>
              <button class="btn btn-primary btn-block" @click="loadData">执行加载</button>
            </div>
          </div>
        </section>

        <section class="panel-block">
          <header class="panel-head">
            <span class="panel-title">样品信息</span>
            <button class="link-btn" @click="showNewSampleModal = true">新建 / 编辑</button>
          </header>
          <div class="panel-body">
            <div id="sampleDisplay" class="param-display">{{ sampleSummary || '尚未设置样品参数' }}</div>
          </div>
        </section>

        <section class="panel-block">
          <header class="panel-head">
            <span class="panel-title">杆参数</span>
            <button class="link-btn" @click="openHopkinsonModal">新建 / 编辑</button>
          </header>
          <div class="panel-body">
            <div id="rodParameters" class="param-display">{{ barSummary || '尚未设置杆参数' }}</div>
          </div>
        </section>
      </div>
    </aside>

    <main class="main-content">
      <div class="toolbar">
        <nav class="chart-tabs">
          <button 
            v-for="t in chartTabs" 
            :key="t" 
            :class="['tab-item', { active: t === currentTab }]"
            @click="showChart(t)" 
          >
            {{ t }}
          </button>
        </nav>
        <div class="toolbar-right">
          <button
            v-if="currentTab === '时域对齐'"
            type="button"
            class="crop-btn"
            :class="{ active: cropPlacing }"
            @click="toggleCropPlacing"
          >
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
              <path d="M12 21V5" />
              <path d="M7 10l5-5 5 5" />
            </svg>
            {{ cropPlacing ? '点击波形放置起点' : (cropStartTime === null ? '放置波形起点' : '重新放置起点') }}
          </button>
          <span v-if="currentTab === '原始波形'" class="toolbar-hint">Ctrl + 拖拽选取区间 · 点击曲线固定读数</span>
          <span v-else-if="currentTab === '时域对齐'" class="toolbar-hint">拖动虚线可调整计算起点</span>
          <span v-else class="toolbar-hint">点击曲线固定读数</span>
        </div>
      </div>

      <div class="chart-toolbar">
        <span class="chart-toolbar-label">曲线显示</span>
        <div class="cat-btns">
          <button
            v-for="cat in currentCategories"
            :key="cat.label"
            type="button"
            class="cat-btn"
            :class="{ off: isCategoryHidden(currentTab, cat.label) }"
            @click="toggleCategory(currentTab, cat.label)"
          >
            {{ cat.label }}
          </button>
        </div>
      </div>

      <div class="chart-wrapper">
        <div ref="chartRef" class="echarts-dom"></div>

        <div v-if="chartLegend.length" class="chart-legend" :style="floatingLegendStyle">
          <div v-for="item in chartLegend" :key="item.name" class="chart-legend-row">
            <span class="chart-legend-dot" :style="{ background: item.color }"></span>
            <span class="chart-legend-name" :title="item.name">{{ item.name }}</span>
          </div>
        </div>

        <div v-if="currentTab === '计算结果' && tests.length > 1" class="result-compare" :style="floatingCompareStyle">
          <div class="result-compare-title">结果对照</div>
          <label v-for="t in tests" :key="t.id" class="result-compare-item">
            <input
              type="checkbox"
              :checked="t.id === activeTestId ? !!t.hasResult : !!resultSelection[t.id]"
              :disabled="t.id === activeTestId || !t.hasResult"
              @change="toggleResultTest(t.id, $event.target.checked)"
            />
            <span :title="t.name">{{ t.name }}</span>
          </label>
        </div>

        <div
          v-if="currentTab === '时域对齐' && cropStartTime !== null"
          class="crop-line"
          :class="{ dragging: cropDragging }"
          :style="{ left: cropLineLeft + 'px', top: cropLineTop + 'px', height: cropLineHeight + 'px' }"
          @mousedown="startCropDrag"
        >
          <span class="crop-line-tag">{{ cropTimeLabel }}</span>
        </div>
        <Transition name="fade">
          <div v-if="pinnedTip" class="pin-tooltip" :style="pinnedTip.style">
            <div class="pin-head">{{ pinnedTip.axisText }}</div>
            <div class="pin-body">
              <div v-for="row in pinnedTip.rows" :key="row.name" class="pin-series">
                <span class="pin-dot" :style="{ background: row.color }"></span>
                <span class="pin-name">{{ row.name }}</span>
                <span class="pin-values">
                  <span class="pin-key">X</span><code class="pin-val">{{ row.x }}</code>
                  <span class="pin-key">Y</span><code class="pin-val">{{ row.y }}</code>
                </span>
              </div>
            </div>
            <span class="pin-close" title="关闭" @click.stop="closePinnedTip">✕</span>
          </div>
        </Transition>
      </div>
    </main>

    <!-- 右侧：按处理流程分组 -->
    <aside class="sidebar right-sidebar">
      <div class="sidebar-content">
        <section class="panel-block">
          <header class="panel-head">
            <span class="step-no">01</span>
            <span class="panel-title">高频滤波</span>
          </header>
          <div class="panel-body">
            <div class="input-item">
              <span class="sub-label">入射波</span>
              <select class="modern-select" v-model="incFilter.type" @change="applyFilter('inc')">
                <option value="none">不滤波</option>
                <option value="butterworth">巴特沃斯低通</option>
                <option value="chebyshev">切比雪夫低通</option>
                <option value="fir">汉明窗 FIR 低通</option>
              </select>
            </div>
            <div v-if="incFilter.type !== 'none'" class="filter-cutoff">
              <span class="sub-label">截止频率</span>
              <input type="number" v-model.number="incFilter.cutoff" class="mini-input" step="1000" min="0" @keyup.enter="applyFilter('inc')" @change="applyFilter('inc')" />
              <span class="unit-label">Hz</span>
            </div>

            <div class="input-item">
              <span class="sub-label">透射波</span>
              <select class="modern-select" v-model="transFilter.type" @change="applyFilter('trans')">
                <option value="none">不滤波</option>
                <option value="butterworth">巴特沃斯低通</option>
                <option value="chebyshev">切比雪夫低通</option>
                <option value="fir">汉明窗 FIR 低通</option>
              </select>
            </div>
            <div v-if="transFilter.type !== 'none'" class="filter-cutoff">
              <span class="sub-label">截止频率</span>
              <input type="number" v-model.number="transFilter.cutoff" class="mini-input" step="1000" min="0" @keyup.enter="applyFilter('trans')" @change="applyFilter('trans')" />
              <span class="unit-label">Hz</span>
            </div>
          </div>
        </section>

        <section class="panel-block">
          <header class="panel-head">
            <span class="step-no">02</span>
            <span class="panel-title">基线调整</span>
          </header>
          <div class="panel-body">
            <div class="input-item">
              <span class="sub-label">入射波</span>
              <div class="number-row">
                <input type="number" v-model.number="waveParams.inc" class="mini-input" @keyup.enter="syncWaveParams" @change="syncWaveParams" />
                <span class="unit-label">mV</span>
              </div>
            </div>

            <div class="input-item">
              <span class="sub-label">透射波</span>
              <div class="number-row">
                <input type="number" v-model.number="waveParams.trans" class="mini-input" @keyup.enter="syncWaveParams" @change="syncWaveParams" />
                <span class="unit-label">mV</span>
              </div>
            </div>

            <button class="btn btn-outline btn-block" @click="autoBaseline">自动基线调整</button>
          </div>
        </section>

        <section class="panel-block">
          <header class="panel-head">
            <span class="step-no">03</span>
            <span class="panel-title">时域对齐</span>
          </header>
          <div class="panel-body">
            <div class="input-item">
              <span class="sub-label">对齐方式</span>
              <select class="modern-select" v-model="alignMethod">
                <option value="gb">国标对齐</option>
                <option value="peak">波峰对齐</option>
                <option value="time">时间轴对齐</option>
                <option value="manual">手动调整</option>
              </select>
            </div>

            <div v-if="alignMethod=='manual'" class="sub-panel">
              <div class="input-item">
                <span class="sub-label">入射波</span>
                <div class="number-row">
                  <input type="number" v-model.number="alignOffsetParams.inc" class="mini-input expanded-input" @keyup.enter="syncAlignOffset" @change="syncAlignOffset" />
                  <span class="unit-label">点</span>
                </div>
              </div>
              <div class="input-item">
                <span class="sub-label">反射波</span>
                <div class="number-row">
                  <input type="number" v-model.number="alignOffsetParams.ref" class="mini-input expanded-input" @keyup.enter="syncAlignOffset" @change="syncAlignOffset" />
                  <span class="unit-label">点</span>
                </div>
              </div>
              <div class="input-item">
                <span class="sub-label">透射波</span>
                <div class="number-row">
                  <input type="number" v-model.number="alignOffsetParams.trans" class="mini-input expanded-input" @keyup.enter="syncAlignOffset" @change="syncAlignOffset" />
                  <span class="unit-label">点</span>
                </div>
              </div>
            </div>

            <button class="btn btn-primary btn-block" @click="handleAlign">应用对齐</button>
          </div>
        </section>

        <section class="panel-block">
          <header class="panel-head">
            <span class="step-no">04</span>
            <span class="panel-title">计算与导出</span>
          </header>
          <div class="panel-body">
            <div class="input-item">
              <span class="sub-label">计算方法</span>
              <select class="modern-select" v-model="calcMethod">
                <option value="incAndTrans">双波法(入射+透射)</option>
                <option value="refAndTrans">双波法(反射+透射)</option>
                <option value="threeWave">三波法</option>
              </select>
            </div>

            <button class="btn btn-run btn-block" @click="startCalculation">开始计算</button>

            <div v-if="calculating" class="progress-container">
              <div class="progress-bar" :style="{ width: progress + '%' }"></div>
            </div>

            <div class="input-item">
              <span class="sub-label">导出格式</span>
              <select class="modern-select" v-model="exportFormat">
                <option value="xlsx">Excel</option>
                <option value="mat">MATLAB</option>
                <option value="csv">CSV</option>
              </select>
            </div>

            <button class="btn btn-outline btn-block" @click="exportResults">导出结果</button>
          </div>
        </section>
      </div>
    </aside>
  </div>

  <Transition name="fade">
    <div v-if="confirmState.visible" class="modal-overlay confirm-overlay" @click.self="resolveConfirm(false)">
      <div class="modal-content confirm-modal">
        <h3>{{ confirmState.title }}</h3>
        <p class="confirm-message">{{ confirmState.message }}</p>
        <div class="modal-footer">
          <button class="btn btn-outline" @click="resolveConfirm(false)">{{ confirmState.cancelText }}</button>
          <button
            class="btn"
            :class="confirmState.danger ? 'btn-danger' : 'btn-primary'"
            @click="resolveConfirm(true)"
          >{{ confirmState.confirmText }}</button>
        </div>
      </div>
    </div>
  </Transition>

  <Transition name="fade">
    <div v-if="closeState.visible" class="modal-overlay confirm-overlay" @click.self="resolveClose('cancel')">
      <div class="modal-content confirm-modal">
        <h3>保存项目</h3>
        <p class="confirm-message">当前项目有未保存的修改，是否保存后退出？</p>
        <div class="modal-footer close-actions">
          <button class="btn btn-outline" :disabled="closeState.saving" @click="resolveClose('cancel')">取消</button>
          <button class="btn btn-outline" :disabled="closeState.saving" @click="resolveClose('discard')">不保存</button>
          <button class="btn btn-primary" :disabled="closeState.saving" @click="resolveClose('save')">
            {{ closeState.saving ? '保存中…' : '保存并退出' }}
          </button>
        </div>
      </div>
    </div>
  </Transition>

  <div v-if="showSerialChooseModal" class="modal-overlay">
    <div class="modal-content">
      <h3>标记波形区间</h3>
      <p class="modal-sub">选定范围：{{ range.start.toFixed(6) }} — {{ range.end.toFixed(6) }}</p>
      
      <div class="form-group">
        <label>波形类型</label>
        <select v-model="selectedType" class="modern-select">
          <option value="incident">入射波 (Incident)</option>
          <option value="reflected">反射波 (Reflected)</option>
          <option value="transmitted">透射波 (Transmitted)</option>
        </select>
      </div>

      <div class="modal-footer">
        <button class="btn btn-outline" @click="showSerialChooseModal = false">取消</button>
        <button class="btn btn-primary" @click="confirmRange">确定</button>
      </div>
    </div>
  </div>

  <div v-if="hasOpenedHopkinsonModal" v-show="showNewHopkinsonModal" class="modal-overlay">
    <HopkinsonModal 
      @close="showNewHopkinsonModal = false" 
      @save="handleBarSave" 
    />
  </div>

  <div class="modal-overlay" v-if="showNewSampleModal"> 
    <SampleModal 
    @close="showNewSampleModal = false"
    @save="handleSampleSave"
    ></SampleModal>
  </div>

  <Transition name="fade">
    <div v-if="showUpdateModal" class="update-modal-overlay" @click="showUpdateModal = false">
      <div class="update-card" @click.stop>
        <div class="update-head">
          <span class="update-badge">发现新版本</span>
          <button class="update-close" type="button" aria-label="关闭" @click="showUpdateModal = false">×</button>
        </div>

        <div class="version-switch">
          <div class="version-chip">
            <span class="version-label">当前版本</span>
            <span class="version-value">{{ latestInfo.currentVersion }}</span>
          </div>
          <span class="version-arrow">→</span>
          <div class="version-chip version-chip-new">
            <span class="version-label">最新版本</span>
            <span class="version-value">{{ latestInfo.version }}</span>
          </div>
        </div>

        <div class="source-row">
          <label for="updateSource">下载源</label>
          <select id="updateSource" v-model="selectedSource" class="modern-select">
            <option v-for="s in downloadSources" :key="s.key" :value="s.key">{{ s.label }}</option>
          </select>
        </div>
        <p class="source-hint">下载失败时可切换其他源重试</p>

        <div class="update-actions">
          <button class="btn btn-outline" @click="showUpdateModal = false">稍后再说</button>
          <button class="btn btn-primary" @click="doDownload()">开始下载</button>
        </div>
      </div>
    </div>
  </Transition>

  <Transition name="fade">
    <div v-if="updateState === 'downloading'" class="update-modal-overlay">
      <div class="update-card" @click.stop>
        <div class="update-head">
          <span class="update-badge">正在下载更新</span>
          <span class="update-version-tag">{{ latestInfo.version }}</span>
        </div>

        <div class="progress-head">
          <span class="progress-percent">{{ downloadTotal > 0 ? downloadPercent.toFixed(1) + '%' : '下载中' }}</span>
          <span class="progress-size">
            {{ formatBytes(downloadReceived) }}<template v-if="downloadTotal > 0"> / {{ formatBytes(downloadTotal) }}</template>
          </span>
        </div>
        <div class="progress-track">
          <div
            class="progress-fill"
            :class="{ indeterminate: downloadTotal <= 0 }"
            :style="downloadTotal > 0 ? { width: downloadPercent + '%' } : null"
          ></div>
        </div>
        <p class="source-hint">下载完成后会提示是否立即安装</p>

        <div class="update-actions">
          <button class="btn btn-outline" @click="cancelDownload">取消下载</button>
        </div>
      </div>
    </div>
  </Transition>

  <Transition name="fade">
    <div v-if="updateState === 'ready' || updateState === 'installing'" class="update-modal-overlay">
      <div class="update-card" @click.stop>
        <div class="update-head">
          <span class="update-badge update-badge-done">{{ updateState === 'installing' ? '正在安装' : '下载完成' }}</span>
          <span class="update-version-tag">{{ latestInfo.version }}</span>
        </div>

        <h2 class="update-title">{{ updateState === 'installing' ? '正在启动安装程序' : '安装包已准备好' }}</h2>
        <p class="update-desc">
          {{ updateState === 'installing' ? '软件即将关闭，请按安装向导完成更新' : '是否现在安装新版本？安装时软件会自动关闭。' }}
        </p>

        <div v-if="updateState === 'ready'" class="update-actions">
          <button class="btn btn-outline" @click="updateState = 'idle'">稍后安装</button>
          <button class="btn btn-primary" @click="installNow">立即更新</button>
        </div>
      </div>
    </div>
  </Transition>
</template>

<style scoped>
/* ================= 设计变量：深靛蓝侧栏 + 浅蓝灰工作区 ================= */
.decoder-content,
.modal-overlay,
.update-modal-overlay {
  --bg-app: #edf1f8;
  --bg-panel: #ffffff;
  --bg-strip: #f1f5fc;
  --bg-well: #eef3fb;
  --line: #d9e2f1;
  --line-soft: #e7edf7;
  --text-1: #1e2740;
  --text-2: #4d5b78;
  --text-3: #8b98b4;
  --brand: #4e69b5;
  --brand-dark: #3f579c;
  --accent: #4facfe;
  --accent-dark: #2f8fe0;
  --accent-weak: rgba(79, 172, 254, 0.14);
  --nav-bg: #232c49;
  --nav-bg-2: #2b3557;
  --nav-line: rgba(255, 255, 255, 0.08);
  --nav-text: #e6ecf9;
  --nav-text-dim: #8a97b5;
  --green: #2f9e6a;
  --green-light: #41b883;
  --mono: Consolas, "SFMono-Regular", "Roboto Mono", monospace;
}

/* ================= 整体框架 ================= */
.decoder-content {
  flex: 1;
  display: flex;
  min-width: 0;
  min-height: 0;
  background: var(--bg-app);
  color: var(--text-1);
  font-size: 13px;
  text-align: left;
}

/* ---------- 侧边栏 ---------- */
.sidebar {
  height: 100%;
  position: relative;
  flex-shrink: 0;
  z-index: 10;
  display: flex;
  background: var(--bg-panel);
}

.sidebar-content {
  box-sizing: border-box;
  height: 100%;
  display: flex;
  flex-direction: column;
  white-space: nowrap;
  overflow-y: auto;
  overflow-x: hidden;
  scroll-behavior: smooth;
  padding-bottom: 20px;
}

.sidebar-content::-webkit-scrollbar { width: 6px; }
.sidebar-content::-webkit-scrollbar-track { background: transparent; }
.sidebar-content::-webkit-scrollbar-thumb { background: #c4d2e8; border-radius: 3px; }
.sidebar-content::-webkit-scrollbar-thumb:hover { background: #a9bcd9; }

.left-sidebar {
  width: 260px;
  background: var(--nav-bg);
  border-right: 1px solid #1a2138;
  box-shadow: 3px 0 12px rgba(23, 31, 56, 0.16);
}

.left-sidebar .sidebar-content { width: 256px; }

.left-sidebar .sidebar-content::-webkit-scrollbar-thumb { background: rgba(255, 255, 255, 0.14); }
.left-sidebar .sidebar-content::-webkit-scrollbar-thumb:hover { background: rgba(255, 255, 255, 0.26); }

.right-sidebar {
  width: 260px;
  min-width: 260px;
  max-width: 260px;
  background: #f3f7fd;
  border-left: 1px solid var(--line);
}

.right-sidebar .sidebar-content { width: 100%; }

/* ---------- 分区：底色 + 细分割线分层，避免卡片堆叠 ---------- */
.panel-block {
  background: #fbfcff;
  border-bottom: 1px solid var(--line-soft);
}

.panel-block:nth-child(even) { background: #f6f9fe; }

.panel-block:last-child { border-bottom: none; }

.panel-head {
  display: flex;
  align-items: center;
  gap: 8px;
  height: 34px;
  padding: 0 14px;
  background: linear-gradient(90deg, #eaf1fc, #f7faff);
  border-bottom: 1px solid var(--line-soft);
}

.panel-title {
  display: flex;
  align-items: center;
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.1em;
  color: #45537a;
}

.left-sidebar .panel-block {
  background: transparent;
}

.left-sidebar .panel-head {
  background: rgba(255, 255, 255, 0.055);
  border-bottom: 1px solid var(--nav-line);
}

.left-sidebar .panel-title { color: #a9b8dd; }

.left-sidebar .panel-title::before {
  content: "";
  width: 2px;
  height: 10px;
  margin-right: 7px;
  border-radius: 1px;
  background: var(--accent);
  box-shadow: 0 0 6px rgba(79, 172, 254, 0.8);
}

.panel-meta {
  margin-left: auto;
  font-family: var(--mono);
  font-size: 10px;
  letter-spacing: 0.08em;
  color: #9db0d8;
}

.step-no {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-width: 19px;
  height: 16px;
  padding: 0 3px;
  box-sizing: border-box;
  border: 1px solid #c9d7ef;
  border-radius: 3px;
  background: #e9f1fd;
  font-family: var(--mono);
  font-size: 10px;
  font-weight: 700;
  color: var(--brand);
}

.panel-body {
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding: 12px 14px 14px;
}

/* ---------- 文件行 ---------- */
.file-row {
  display: flex;
  align-items: center;
  gap: 8px;
  width: 100%;
  box-sizing: border-box;
  padding: 7px 9px;
  text-align: left;
  font-family: inherit;
  font-size: 12px;
  color: var(--nav-text);
  background: var(--nav-bg-2);
  border: 1px solid #46507a;
  border-radius: 4px;
  cursor: pointer;
  transition: border-color 0.15s, background 0.15s;
}

.file-row:hover {
  background: #333e68;
  border-color: #5d6ba6;
}

.file-role {
  flex-shrink: 0;
  padding: 2px 5px;
  border-radius: 3px;
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.02em;
  color: #8fd3ff;
  background: rgba(79, 172, 254, 0.16);
}

.file-role.trans {
  color: #86e2b6;
  background: rgba(65, 184, 131, 0.16);
}

.file-name {
  flex: 1;
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.file-row.empty .file-name { color: #7b88a8; }

.file-rows {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 34px;
  gap: 8px;
  align-items: stretch;
}

.file-stack {
  display: flex;
  flex-direction: column;
  gap: 8px;
  min-width: 0;
}

.swap-btn {
  display: flex;
  align-items: center;
  justify-content: center;
  width: 34px;
  padding: 0;
  color: #8fc4ff;
  background: var(--nav-bg-2);
  border: 1px solid #46507a;
  border-radius: 4px;
  cursor: pointer;
  transition: background 0.15s, border-color 0.15s, color 0.15s;
}

.swap-btn svg {
  width: 16px;
  height: 16px;
}

.swap-btn:hover:not(:disabled) {
  background: #333e68;
  border-color: #5d6ba6;
  color: #cde7ff;
}

.swap-btn:disabled {
  opacity: 0.4;
  cursor: not-allowed;
}

/* ---------- 样品 / 杆参数摘要 ---------- */
.param-display {
  padding: 2px 0;
  font-size: 12px;
  line-height: 1.6;
  color: var(--nav-text);
  word-break: break-all;
}

/* ---------- 按钮 ---------- */
.btn {
  font-family: inherit;
  font-size: 12px;
  font-weight: 600;
  letter-spacing: 0.02em;
  padding: 7px 12px;
  border: 1px solid transparent;
  border-radius: 4px;
  cursor: pointer;
  transition: background 0.15s, border-color 0.15s, color 0.15s;
}

.btn-block { width: 100%; }

.btn-primary {
  color: #ffffff;
  background: linear-gradient(135deg, var(--brand), var(--accent));
  border-color: transparent;
  box-shadow: 0 2px 8px rgba(78, 105, 181, 0.28);
}

.btn-primary:hover {
  background: linear-gradient(135deg, var(--brand-dark), var(--accent-dark));
  box-shadow: 0 4px 12px rgba(78, 105, 181, 0.34);
}

.btn-run {
  padding: 9px 12px;
  font-size: 13px;
  letter-spacing: 0.08em;
  color: #ffffff;
  background: linear-gradient(135deg, var(--green), var(--green-light));
  border-color: transparent;
  box-shadow: 0 2px 8px rgba(47, 158, 106, 0.26);
}

.btn-run:hover {
  background: linear-gradient(135deg, #28875a, #37a575);
  box-shadow: 0 4px 12px rgba(47, 158, 106, 0.32);
}

.btn-outline {
  color: var(--text-2);
  background: #ffffff;
  border-color: #cfdaea;
}

.btn-outline:hover {
  background: #f2f7fe;
  border-color: #b3c5de;
  color: var(--brand);
}

.btn-neutral {
  color: #4d5b78;
  background: #e9eefa;
  border-color: #d5e0f0;
}

.btn-neutral:hover { background: #dee7f7; }

.link-btn {
  margin-left: auto;
  padding: 2px 6px;
  font-family: inherit;
  font-size: 11px;
  font-weight: 600;
  color: #8fc4ff;
  background: transparent;
  border: 1px solid transparent;
  border-radius: 3px;
  cursor: pointer;
}

.link-btn:hover { background: rgba(79, 172, 254, 0.16); }

/* ---------- 左侧测试列表 ---------- */
.btn-side {
  font-family: inherit;
  font-size: 12px;
  font-weight: 600;
  padding: 7px 12px;
  color: #cfe0ff;
  background: var(--nav-bg-2);
  border: 1px solid #46507a;
  border-radius: 4px;
  cursor: pointer;
  transition: background 0.15s, border-color 0.15s, color 0.15s;
}

.btn-side:hover {
  background: #333e68;
  border-color: #5d6ba6;
  color: #e6f1ff;
}

/* 项目名称 */
.project-name-row {
  display: flex;
  align-items: center;
  gap: 8px;
}

.project-name-label {
  flex-shrink: 0;
  font-size: 11px;
  color: #7d8bb0;
}

.project-name-input {
  flex: 1;
  min-width: 0;
  box-sizing: border-box;
  padding: 5px 8px;
  font-family: inherit;
  font-size: 12px;
  color: #e6f1ff;
  background: #283152;
  border: 1px solid #46507a;
  border-radius: 4px;
  outline: none;
  transition: border-color 0.15s, box-shadow 0.15s;
}

.project-name-input:hover { border-color: #5d6ba6; }

.project-name-input:focus {
  border-color: var(--accent);
  box-shadow: 0 0 0 3px rgba(79, 172, 254, 0.15);
}

.project-name-text {
  flex: 1;
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  font-size: 12px;
  color: #e6f1ff;
}

.project-edit {
  flex-shrink: 0;
  padding: 2px 4px;
  font-size: 12px;
  line-height: 1;
  color: #a9b7d6;
  background: transparent;
  border: none;
  border-radius: 3px;
  cursor: pointer;
  opacity: 0.6;
  transform: scaleX(-1);
  transition: opacity 0.15s, color 0.15s, background 0.15s;
}

.project-name-row:hover .project-edit { opacity: 1; }

.project-edit:hover {
  color: var(--accent);
  background: rgba(79, 172, 254, 0.12);
}

/* 项目管理：三个按钮并排一行 */
.project-actions {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 6px;
}

.project-actions .btn-side {
  padding: 7px 2px;
  font-size: 12px;
  white-space: nowrap;
}

.test-group {
  display: flex;
  flex-direction: column;
  gap: 7px;
  padding: 9px 10px 10px;
  background: rgba(10, 16, 34, 0.34);
  border: 1px solid #3a4569;
  border-radius: 6px;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.04);
}

.test-group-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}

.group-caption {
  font-size: 10.5px;
  font-weight: 600;
  letter-spacing: 0.1em;
  color: #7d8bb0;
}

.test-add-btn {
  padding: 2px 6px;
  font-size: 11px;
}

.test-list {
  list-style: none;
  margin: 0;
  padding: 0 2px 0 0;
  display: flex;
  flex-direction: column;
  gap: 6px;
  max-height: 168px;
  overflow-y: auto;
}

.test-list::-webkit-scrollbar { width: 5px; }
.test-list::-webkit-scrollbar-thumb { background: rgba(255, 255, 255, 0.16); border-radius: 3px; }
.test-list::-webkit-scrollbar-thumb:hover { background: rgba(255, 255, 255, 0.28); }

.test-item {
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 7px 9px;
  border: 1px solid #3b4569;
  border-radius: 4px;
  background: #283152;
  color: var(--nav-text);
  font-size: 12px;
  cursor: pointer;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.04);
  transition: background 0.15s, border-color 0.15s, box-shadow 0.15s;
}

.test-item:hover {
  background: #303a5c;
  border-color: #55628f;
}

.test-item.active {
  background: linear-gradient(135deg, rgba(79, 172, 254, 0.22), rgba(78, 105, 181, 0.1));
  border-color: rgba(79, 172, 254, 0.8);
  box-shadow: 0 2px 10px rgba(20, 110, 210, 0.18), inset 2px 0 0 var(--accent);
}

.test-item.active .test-name {
  color: #ffffff;
  font-weight: 600;
}

.test-name {
  flex: 1;
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.test-tag {
  flex-shrink: 0;
  padding: 1px 5px;
  border: 1px solid rgba(65, 184, 131, 0.32);
  border-radius: 3px;
  font-size: 10px;
  color: #86e2b6;
  background: rgba(65, 184, 131, 0.16);
}

.test-tag.data {
  color: #8fd3ff;
  background: rgba(79, 172, 254, 0.16);
  border-color: rgba(79, 172, 254, 0.32);
}

.test-del {
  flex-shrink: 0;
  width: 16px;
  height: 16px;
  padding: 0;
  font-size: 13px;
  line-height: 1;
  color: #8a97b5;
  background: transparent;
  border: none;
  border-radius: 3px;
  cursor: pointer;
  opacity: 0.55;
  transition: background 0.15s, color 0.15s, opacity 0.15s;
}

.test-del:hover {
  color: #ff9b9b;
  background: rgba(229, 62, 62, 0.25);
}

.test-edit {
  flex-shrink: 0;
  width: 16px;
  height: 16px;
  padding: 0;
  font-size: 12px;
  line-height: 1;
  color: #8a97b5;
  background: transparent;
  border: none;
  border-radius: 3px;
  cursor: pointer;
  opacity: 0.55;
  transform: scaleX(-1);
  transition: background 0.15s, color 0.15s, opacity 0.15s;
}

.test-item:hover .test-edit,
.test-item:hover .test-del {
  opacity: 1;
}

.test-edit:hover {
  color: #9fd0ff;
  background: rgba(79, 172, 254, 0.2);
}

.test-rename-input {
  flex: 1;
  min-width: 0;
  box-sizing: border-box;
  padding: 2px 6px;
  font-family: inherit;
  font-size: 12px;
  color: #e6f1ff;
  background: #1d2540;
  border: 1px solid var(--accent);
  border-radius: 3px;
  outline: none;
}

.test-file-block {
  display: flex;
  flex-direction: column;
  gap: 9px;
  padding-top: 10px;
  border-top: 1px solid var(--nav-line);
}

.test-file-head {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 8px;
}

.test-file-name {
  overflow: hidden;
  font-size: 12px;
  font-weight: 600;
  color: #8fd3ff;
  text-overflow: ellipsis;
  white-space: nowrap;
}

/* ================= 主视图 ================= */
.main-content {
  flex: 1;
  display: flex;
  flex-direction: column;
  min-width: 0;
  min-height: 0;
  padding: 0;
  background: var(--bg-app);
}

.toolbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  height: 40px;
  padding: 0 16px;
  background: var(--bg-panel);
  border-bottom: 1px solid var(--line);
}

.chart-tabs {
  display: flex;
  align-items: stretch;
  height: 100%;
  gap: 2px;
}

.tab-item {
  position: relative;
  height: 100%;
  padding: 0 14px;
  border: none;
  background: transparent;
  font-family: inherit;
  font-size: 12.5px;
  font-weight: 600;
  letter-spacing: 0.02em;
  color: var(--text-3);
  cursor: pointer;
  transition: color 0.15s;
}

.tab-item:hover { color: var(--brand); }

.tab-item.active { color: var(--brand); }

.tab-item.active::after {
  content: "";
  position: absolute;
  left: 10px;
  right: 10px;
  bottom: -1px;
  height: 2px;
  background: linear-gradient(90deg, var(--brand), var(--accent));
}

.toolbar-hint {
  flex-shrink: 1;
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  font-size: 11.5px;
  color: #93a1bd;
  white-space: nowrap;
}

@media (max-width: 900px) {
  .toolbar-hint { display: none; }
}

.toolbar-right {
  display: flex;
  align-items: center;
  gap: 10px;
  min-width: 0;
}

.crop-btn {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  flex-shrink: 0;
  padding: 4px 9px;
  font-family: inherit;
  font-size: 11.5px;
  font-weight: 600;
  color: var(--brand);
  background: #eef4fe;
  border: 1px solid #cfdff3;
  border-radius: 4px;
  cursor: pointer;
  white-space: nowrap;
  transition: background 0.15s, border-color 0.15s, color 0.15s;
}

.crop-btn svg { width: 13px; height: 13px; }

.crop-btn:hover { background: #e2eefc; border-color: #b9d0ec; }

.crop-btn.active {
  color: #ffffff;
  background: linear-gradient(135deg, var(--brand), var(--accent));
  border-color: transparent;
  box-shadow: 0 2px 8px rgba(78, 105, 181, 0.28);
}

.chart-wrapper {
  position: relative;
  flex: 1;
  min-height: 0;
  margin: 12px 16px 16px;
  background: #ffffff;
  border: 1px solid var(--line);
  border-top: 3px solid var(--brand);
  border-radius: 6px;
  box-shadow: 0 2px 10px rgba(78, 105, 181, 0.07);
  overflow: hidden;
}

.echarts-dom { width: 100%; height: 100%; }

/* 计算起点竖线（可拖动） */
.crop-line {
  position: absolute;
  width: 14px;
  margin-left: -7px;
  cursor: ew-resize;
  z-index: 90;
  touch-action: none;
}

.crop-line::before {
  content: "";
  position: absolute;
  top: 0;
  bottom: 0;
  left: 6px;
  border-left: 2px dashed #e6a700;
}

.crop-line.dragging::before {
  border-left-style: solid;
  box-shadow: 0 0 6px rgba(230, 167, 0, 0.45);
}

.crop-line-tag {
  position: absolute;
  top: 6px;
  left: 10px;
  padding: 2px 7px;
  border-radius: 3px;
  background: #232c49;
  border: 1px solid #e6a700;
  color: #ffd479;
  font-family: var(--mono);
  font-size: 11px;
  line-height: 1.5;
  white-space: nowrap;
  pointer-events: none;
  box-shadow: 0 2px 8px rgba(23, 31, 56, 0.25);
}

/* 点击固定的读数标签 */
.pin-tooltip {
  position: absolute;
  min-width: 212px;
  max-width: 340px;
  background: #ffffff;
  border: 1px solid var(--line);
  border-left: 3px solid var(--brand);
  border-radius: 4px;
  box-shadow: 0 8px 22px rgba(30, 39, 64, 0.16);
  font-size: 12px;
  line-height: 1.5;
  text-align: left;
  z-index: 100;
  overflow: hidden;
  user-select: text;
}

.pin-head {
  padding: 6px 26px 6px 10px;
  background: linear-gradient(90deg, #eaf1fc, #f7faff);
  border-bottom: 1px solid var(--line-soft);
  font-family: var(--mono);
  font-size: 11px;
  color: #4d5b78;
}

.pin-body {
  padding: 6px 10px 8px;
}

.pin-series {
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 2px 0;
  white-space: nowrap;
}

.pin-dot {
  display: inline-block;
  width: 7px;
  height: 7px;
  border-radius: 50%;
  flex-shrink: 0;
}

.pin-name {
  font-weight: 600;
  color: var(--text-1);
}

.pin-values {
  display: flex;
  align-items: center;
  gap: 5px;
  margin-left: auto;
  padding-left: 12px;
}

.pin-close {
  position: absolute;
  top: 3px;
  right: 3px;
  display: flex;
  align-items: center;
  justify-content: center;
  width: 18px;
  height: 18px;
  border-radius: 3px;
  color: var(--text-3);
  font-size: 11px;
  cursor: pointer;
  transition: background 0.15s, color 0.15s;
}

.pin-close:hover {
  background: #eef4fe;
  color: var(--brand);
}

.pin-key {
  font-size: 10.5px;
  letter-spacing: 0.04em;
  color: var(--text-3);
}

.pin-val {
  padding: 0 5px;
  font-family: var(--mono);
  font-size: 11.5px;
  color: #3f579c;
  background: #eef4fe;
  border: 1px solid #dce7f6;
  border-radius: 3px;
  user-select: all;
  cursor: text;
}

/* ================= 右侧控件 ================= */
.input-item {
  display: grid;
  grid-template-columns: 68px minmax(0, 1fr);
  align-items: center;
  column-gap: 10px;
}

.input-item > .sub-label { grid-column: 1; }

.input-item > :not(.sub-label) { grid-column: 2; }

.sub-label {
  font-size: 12px;
  color: var(--text-2);
  white-space: nowrap;
}

.number-row {
  display: flex;
  align-items: center;
  gap: 6px;
  min-width: 0;
}

.mini-input {
  flex: 1;
  width: 100%;
  min-width: 0;
  box-sizing: border-box;
  padding: 6px 8px;
  font-family: var(--mono);
  font-size: 12.5px;
  font-variant-numeric: tabular-nums;
  color: var(--text-1);
  text-align: right;
  background: #ffffff;
  border: 1px solid #cfdaea;
  border-radius: 4px;
  transition: border-color 0.15s, box-shadow 0.15s;
}

.mini-input:hover { border-color: #b3c5de; }

.mini-input:focus {
  outline: none;
  border-color: var(--accent-dark);
  box-shadow: 0 0 0 3px rgba(79, 172, 254, 0.18);
}

.unit-label {
  flex-shrink: 0;
  font-size: 11.5px;
  color: var(--text-3);
}

.modern-select {
  width: 100%;
  box-sizing: border-box;
  padding: 6px 26px 6px 9px;
  font-family: inherit;
  font-size: 12.5px;
  color: var(--text-1);
  background-color: #ffffff;
  background-image: url("data:image/svg+xml,%3csvg xmlns='http://www.w3.org/2000/svg' fill='none' viewBox='0 0 20 20'%3e%3cpath stroke='%238b98b4' stroke-linecap='round' stroke-linejoin='round' stroke-width='1.6' d='M6 8l4 4 4-4'/%3e%3c/svg%3e");
  background-repeat: no-repeat;
  background-position: right 7px center;
  background-size: 13px 13px;
  border: 1px solid #cfdaea;
  border-radius: 4px;
  appearance: none;
  -webkit-appearance: none;
  -moz-appearance: none;
  cursor: pointer;
  outline: none;
  transition: border-color 0.15s, box-shadow 0.15s;
}

.modern-select:hover { border-color: #b3c5de; }

.modern-select:focus {
  border-color: var(--accent-dark);
  box-shadow: 0 0 0 3px rgba(79, 172, 254, 0.18);
}

/* 手动微调内嵌区 */
.sub-panel {
  display: grid;
  gap: 7px;
  padding: 9px 10px;
  background: var(--bg-well);
  border: 1px solid #dfe8f6;
  border-radius: 4px;
}

.sub-panel .input-item {
  grid-template-columns: 56px minmax(0, 1fr);
  column-gap: 8px;
}

/* 截止频率行 */
.filter-cutoff {
  display: grid;
  grid-template-columns: 68px minmax(0, 1fr) auto;
  align-items: center;
  column-gap: 10px;
}

/* 图表顶部曲线显示开关 */
.chart-toolbar {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-shrink: 0;
  height: 32px;
  padding: 0 16px;
  overflow-x: auto;
  background: #f7fafe;
  border-bottom: 1px solid var(--line);
}

.chart-toolbar-label {
  flex-shrink: 0;
  font-size: 11px;
  letter-spacing: 0.04em;
  color: var(--text-3);
}

.cat-btns {
  display: flex;
  align-items: center;
  gap: 6px;
}

.cat-btn {
  flex-shrink: 0;
  padding: 3px 9px;
  font-family: inherit;
  font-size: 11.5px;
  font-weight: 600;
  color: #ffffff;
  background: linear-gradient(135deg, var(--brand), var(--accent));
  border: 1px solid transparent;
  border-radius: 999px;
  cursor: pointer;
  transition: background 0.15s, color 0.15s, border-color 0.15s, box-shadow 0.15s;
}

.cat-btn:hover {
  box-shadow: 0 2px 8px rgba(78, 105, 181, 0.25);
}

.cat-btn.off {
  color: var(--text-3);
  background: #ffffff;
  border-color: #d3ddec;
  box-shadow: none;
}

.cat-btn.off:hover {
  color: var(--brand);
  border-color: #b7cbe6;
}

/* 左上角悬浮图例（透明背景，仅颜色与名称） */
.chart-legend {
  position: absolute;
  z-index: 60;
  display: flex;
  flex-direction: column;
  gap: 3px;
  max-width: 240px;
  max-height: 38%;
  overflow-y: auto;
  background: transparent;
  border: none;
  box-shadow: none;
  pointer-events: auto;
}

.chart-legend::-webkit-scrollbar { width: 5px; }
.chart-legend::-webkit-scrollbar-thumb { background: rgba(196, 210, 232, 0.7); border-radius: 3px; }

.chart-legend-row {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 11.5px;
  color: var(--text-2);
  white-space: nowrap;
  text-shadow: 0 0 3px rgba(255, 255, 255, 0.95), 0 1px 1px rgba(255, 255, 255, 0.9);
}

.chart-legend-dot {
  flex-shrink: 0;
  width: 8px;
  height: 8px;
  border-radius: 50%;
}

.chart-legend-name {
  overflow: hidden;
  text-overflow: ellipsis;
}

/* 右下角悬浮的结果对照（半透明，避免遮挡曲线） */
.result-compare {
  position: absolute;
  z-index: 60;
  display: flex;
  flex-direction: column;
  gap: 4px;
  min-width: 132px;
  max-width: 200px;
  max-height: 40%;
  padding: 8px 10px;
  overflow-y: auto;
  background: rgba(255, 255, 255, 0.52);
  border: 1px solid rgba(217, 226, 241, 0.8);
  border-radius: 4px;
  box-shadow: 0 4px 14px rgba(30, 39, 64, 0.08);
  backdrop-filter: blur(2px);
}

.result-compare::-webkit-scrollbar { width: 5px; }
.result-compare::-webkit-scrollbar-thumb { background: #c4d2e8; border-radius: 3px; }

.result-compare-title {
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.04em;
  color: var(--text-3);
}

.result-compare-item {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 11.5px;
  color: var(--text-2);
  cursor: pointer;
}

.result-compare-item span {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.result-compare-item input {
  flex-shrink: 0;
  margin: 0;
  accent-color: var(--brand);
}

.result-compare-item input:disabled {
  cursor: default;
}

/* 进度条 */
.progress-container {
  height: 4px;
  background: #e2eafa;
  border-radius: 2px;
  overflow: hidden;
}

.progress-bar {
  height: 100%;
  background: linear-gradient(90deg, var(--green), var(--green-light));
  transition: width 0.3s;
}

/* 结果对照 */

/* ================= 弹窗 ================= */
.modal-overlay {
  position: fixed;
  inset: 0;
  display: flex;
  justify-content: center;
  align-items: center;
  background: rgba(20, 27, 48, 0.55);
  backdrop-filter: blur(2px);
  z-index: 999;
}

.modal-content {
  width: 360px;
  box-sizing: border-box;
  padding: 0 22px 18px;
  background: #ffffff;
  border: 1px solid var(--line);
  border-radius: 8px;
  box-shadow: 0 20px 50px rgba(15, 23, 42, 0.28);
  color: var(--text-1);
  text-align: left;
  overflow: hidden;
}

.modal-content h3 {
  margin: 0 -22px 14px;
  padding: 13px 22px;
  font-size: 14px;
  font-weight: 600;
  letter-spacing: 0.02em;
  color: #ffffff;
  background: linear-gradient(135deg, var(--brand), var(--accent));
}

.modal-sub {
  margin: 0 0 14px;
  padding-bottom: 12px;
  border-bottom: 1px solid var(--line-soft);
  font-family: var(--mono);
  font-size: 12px;
  color: var(--text-2);
}

/* 自定义确认弹窗 */
.confirm-overlay { z-index: 1200; }

.confirm-modal { width: 380px; }

.confirm-message {
  margin: 16px 0 0;
  font-size: 12.5px;
  line-height: 1.7;
  color: var(--text-2);
  word-break: break-word;
}

.btn-danger {
  color: #ffffff;
  background: linear-gradient(135deg, #d64545, #f56565);
  border-color: transparent;
  box-shadow: 0 2px 8px rgba(214, 69, 69, 0.25);
}

.btn-danger:hover {
  background: linear-gradient(135deg, #c53030, #e53e3e);
  box-shadow: 0 4px 12px rgba(214, 69, 69, 0.32);
}

.form-group {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.form-group label {
  font-size: 12px;
  color: var(--text-2);
}

.modal-footer {
  display: flex;
  justify-content: flex-end;
  gap: 8px;
  margin-top: 18px;
}

/* 更新提示 */
.update-modal-overlay {
  position: fixed;
  inset: 0;
  display: flex;
  justify-content: center;
  align-items: center;
  background: rgba(20, 27, 48, 0.55);
  backdrop-filter: blur(2px);
  z-index: 10000;
}

.update-card {
  width: 400px;
  box-sizing: border-box;
  padding: 20px 22px 18px;
  text-align: left;
  background: #ffffff;
  border: 1px solid var(--line-soft);
  border-radius: 12px;
  box-shadow: 0 24px 60px rgba(15, 23, 42, 0.24);
}

.update-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}

.update-badge {
  display: inline-flex;
  align-items: center;
  padding: 4px 10px;
  border-radius: 999px;
  font-size: 12px;
  font-weight: 600;
  letter-spacing: 0.2px;
  color: var(--brand-dark);
  background: #eef4ff;
}

.update-badge-done {
  color: #2f7d4f;
  background: #e8f7ee;
}

.update-close {
  display: flex;
  align-items: center;
  justify-content: center;
  width: 26px;
  height: 26px;
  padding: 0;
  font-size: 18px;
  line-height: 1;
  color: var(--text-3);
  background: transparent;
  border: none;
  border-radius: 6px;
  cursor: pointer;
  transition: background 0.15s, color 0.15s;
}

.update-close:hover {
  color: var(--text-1);
  background: var(--bg-strip);
}

.update-version-tag {
  font-family: var(--mono);
  font-size: 12px;
  color: var(--text-3);
}

.version-switch {
  display: flex;
  align-items: center;
  gap: 10px;
  margin: 18px 0 4px;
}

.version-chip {
  flex: 1;
  min-width: 0;
  padding: 10px 12px;
  background: #f7f9fd;
  border: 1px solid var(--line-soft);
  border-radius: 8px;
}

.version-chip-new {
  background: #f2f7ff;
  border-color: #cfe0f8;
}

.version-label {
  display: block;
  margin-bottom: 4px;
  font-size: 11px;
  color: var(--text-3);
}

.version-value {
  display: block;
  overflow: hidden;
  font-family: var(--mono);
  font-size: 14px;
  font-weight: 600;
  color: var(--text-1);
  text-overflow: ellipsis;
  white-space: nowrap;
}

.version-chip-new .version-value {
  color: var(--brand-dark);
}

.version-arrow {
  flex: 0 0 auto;
  font-size: 14px;
  color: var(--text-3);
}

.source-row {
  display: flex;
  align-items: center;
  gap: 10px;
  margin-top: 16px;
  text-align: left;
}

.source-row label {
  flex: 0 0 auto;
  font-size: 12.5px;
  color: var(--text-2);
}

.source-row .modern-select {
  flex: 1;
}

.source-hint {
  margin: 6px 0 0;
  font-size: 11.5px;
  color: var(--text-3);
  text-align: left;
}

.update-actions {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 10px;
  margin-top: 18px;
}

.update-actions .btn {
  height: 36px;
  padding: 0 12px;
  box-sizing: border-box;
}

.update-actions .btn:only-child {
  grid-column: 1 / -1;
}

.update-title {
  margin: 18px 0 0;
  font-size: 16px;
  font-weight: 600;
  color: var(--text-1);
}

.update-desc {
  margin: 8px 0 0;
  font-size: 12.5px;
  line-height: 1.6;
  color: var(--text-2);
}

.progress-head {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 12px;
  margin-top: 20px;
}

.progress-percent {
  font-family: var(--mono);
  font-size: 20px;
  font-weight: 600;
  color: var(--text-1);
}

.progress-size {
  font-family: var(--mono);
  font-size: 12px;
  color: var(--text-3);
}

.progress-track {
  position: relative;
  height: 10px;
  margin: 10px 0 0;
  overflow: hidden;
  border-radius: 999px;
  background: #e9eef8;
}

.progress-fill {
  height: 100%;
  width: 0;
  border-radius: 999px;
  background: linear-gradient(90deg, var(--brand), var(--accent));
  transition: width 0.2s linear;
}

.progress-fill.indeterminate {
  width: 35%;
  animation: progress-indeterminate 1.1s ease-in-out infinite;
}

@keyframes progress-indeterminate {
  0% { margin-left: -35%; }
  100% { margin-left: 100%; }
}

/* 过渡 */
.fade-enter-active, .fade-leave-active { transition: opacity 0.3s; }
.fade-enter-from, .fade-leave-to { opacity: 0; }
</style>

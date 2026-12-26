package main

import (
	"Hopkinson_Decoder/backend"
	"bytes"
	"context"
	"encoding/binary"
	"encoding/csv"
	"encoding/json"
	"fmt"
	"log"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/Mr-tang0/pims-gomod/updater"
	"github.com/wailsapp/wails/v2/pkg/runtime"
	"github.com/xuri/excelize/v2"
)

// App struct
type App struct {
	ctx           context.Context
	hopBar        *backend.SignalProcessor
	updateService *updater.UpdateService

	//多测试会话
	tests    []*TestSession
	activeID string
	testSeq  int

	//项目信息
	projectName string
	projectPath string

	//项目修改检测快照
	initialSnapshot []byte
	savedSnapshot   []byte

	//更新安装等内部退出时跳过保存提醒
	skipClosePrompt bool

	//关闭确认弹窗已发给前端，避免重复弹出
	closePrompting bool
}

type APIResponse struct {
	Status  int    `json:"status"`
	Message string `json:"message"`
}

// NewApp creates a new App application struct
func NewApp() *App {
	return &App{}
}

// startup is called when the app starts. The context is saved
// so we can call the runtime methods
func (a *App) startup(ctx context.Context) {
	a.ctx = ctx
	a.updateService = updater.New(updater.Config{})
	a.ensureProject()
	a.ensureTests()
	a.initialSnapshot, _ = a.projectSnapshot()
}

// 定义配置文件的总结构
type ConfigData struct {
	HopkinsonList map[string]backend.HopkinsonBar `json:"hopkinsonList"`
	Sample        backend.Sample                  `json:"sample"`
}

func (a *App) GetLatestRelease() (updater.UpdateResult, error) {
	return a.updateService.GetUpdateInfo()
}

// DownloadUpdate 由软件自身下载更新包，并通过 update:progress 事件推送下载进度
func (a *App) DownloadUpdate(downloadURL string) (string, error) {
	return a.updateService.Download(downloadURL, func(p updater.DownloadProgress) {
		runtime.EventsEmit(a.ctx, "update:progress", p)
	})
}

// CancelUpdateDownload 取消正在进行的更新包下载
func (a *App) CancelUpdateDownload() {
	a.updateService.CancelDownload()
}

// InstallUpdate 启动已下载的安装包，随后退出当前程序以便安装
func (a *App) InstallUpdate(path string) error {
	if err := a.updateService.Install(path); err != nil {
		return err
	}
	a.skipClosePrompt = true
	go func() {
		time.Sleep(1500 * time.Millisecond)
		runtime.Quit(a.ctx)
	}()
	return nil
}

func (a *App) GetConfigPath() string {
	homeDir, err := os.UserHomeDir()
	if err != nil {
		// 如果获取失败，降级使用当前目录
		return "config.json"
	}
	configDir := filepath.Join(homeDir, "Tang", "HopkinsonDecoder")

	_ = os.MkdirAll(configDir, 0755)
	return filepath.Join(configDir, "config.json")
}

// LoadConfig 读取并解析配置
func (a *App) LoadConfig() (ConfigData, error) {
	configPath := a.GetConfigPath()

	// 读取文件
	data, err := os.ReadFile(configPath)

	// 如果文件不存在，则返回一个空的配置结构体
	if err != nil {
		return ConfigData{
			HopkinsonList: make(map[string]backend.HopkinsonBar),
			Sample:        backend.NewDefaultSample(),
		}, nil
	}

	// 解析JSON数据

	var raw struct {
		HopkinsonList map[string]map[string]string `json:"hopkinsonList"`
		Sample        map[string]string            `json:"sample"`
	}

	if err := json.Unmarshal(data, &raw); err != nil {
		println("解析JSON数据失败")
		return ConfigData{}, err
	}

	println("解析JSON数据成功")

	res := ConfigData{
		HopkinsonList: make(map[string]backend.HopkinsonBar),
		Sample:        backend.NewDefaultSample(),
	}

	for name, m := range raw.HopkinsonList {
		bar := backend.HopkinsonBar{
			Type:     name,
			Mode:     m["mode"],
			Material: m["material"],
		}
		// 转换数值型字段
		bar.Diameter, _ = strconv.ParseFloat(m["diameter"], 64)
		bar.YoungSPa, _ = strconv.ParseFloat(m["youngs"], 64)
		bar.SoundVelocity, _ = strconv.ParseFloat(m["soundVelocity"], 64)
		bar.IncidentCoefficient, _ = strconv.ParseFloat(m["incidentCalibrationFactor"], 64)
		bar.TransmittedCoefficient, _ = strconv.ParseFloat(m["transmittedCalibrationFactor"], 64)
		bar.EnableDispersionCorrection = m["enableDispersionCorrection"] == "true"
		bar.PoissonRatio, _ = strconv.ParseFloat(m["poissonRatio"], 64)
		bar.IncidentGaugeToEndDistance, _ = strconv.ParseFloat(m["incidentGaugeToEndDistance"], 64)
		bar.TransmitGaugeToEndDistance, _ = strconv.ParseFloat(m["transmitGaugeToEndDistance"], 64)
		if bar.IncidentCoefficient == 0 && m["calibrationFactor"] != "" {
			bar.IncidentCoefficient, _ = strconv.ParseFloat(m["calibrationFactor"], 64)
		}
		if bar.TransmittedCoefficient == 0 && m["calibrationFactor"] != "" {
			bar.TransmittedCoefficient, _ = strconv.ParseFloat(m["calibrationFactor"], 64)
		}

		res.HopkinsonList[name] = bar
	}

	res.Sample.Name = raw.Sample["name"]
	res.Sample.Number = raw.Sample["number"]
	res.Sample.Material = raw.Sample["material"]
	res.Sample.Shape = raw.Sample["shape"]
	if res.Sample.Shape == "" {
		res.Sample.Shape = "cylinder"
	}
	res.Sample.Diameter, _ = strconv.ParseFloat(raw.Sample["diameter"], 64)
	res.Sample.CrossSectionWidth, _ = strconv.ParseFloat(raw.Sample["crossSectionWidth"], 64)
	res.Sample.CrossSectionLength, _ = strconv.ParseFloat(raw.Sample["crossSectionLength"], 64)
	res.Sample.Length, _ = strconv.ParseFloat(raw.Sample["length"], 64)
	res.Sample.Area, _ = strconv.ParseFloat(raw.Sample["area"], 64)

	return res, nil
}

func (a *App) SaveBarConfig(name string, bar backend.HopkinsonBar) (bool, error) {
	var fullConfig map[string]interface{}
	data, err := os.ReadFile(a.GetConfigPath())
	if err == nil {
		json.Unmarshal(data, &fullConfig)
	}

	if fullConfig == nil {
		fullConfig = make(map[string]interface{})
	}

	if _, ok := fullConfig["hopkinsonList"]; !ok {
		fullConfig["hopkinsonList"] = make(map[string]interface{})
	}

	strBar := map[string]string{
		"mode":                         bar.Mode,
		"material":                     bar.Material,
		"diameter":                     fmt.Sprintf("%v", bar.Diameter),
		"youngs":                       fmt.Sprintf("%v", bar.YoungSPa),
		"soundVelocity":                fmt.Sprintf("%v", bar.SoundVelocity),
		"incidentCalibrationFactor":    fmt.Sprintf("%v", bar.IncidentCoefficient),
		"transmittedCalibrationFactor": fmt.Sprintf("%v", bar.TransmittedCoefficient),
		"enableDispersionCorrection":   fmt.Sprintf("%t", bar.EnableDispersionCorrection),
		"poissonRatio":                 fmt.Sprintf("%v", bar.PoissonRatio),
		"incidentGaugeToEndDistance":   fmt.Sprintf("%v", bar.IncidentGaugeToEndDistance),
		"transmitGaugeToEndDistance":   fmt.Sprintf("%v", bar.TransmitGaugeToEndDistance),
	}

	list := fullConfig["hopkinsonList"].(map[string]interface{})
	list[name] = strBar

	finalData, err := json.MarshalIndent(fullConfig, "", "    ")
	if err != nil {
		return false, err
	}

	err = os.WriteFile(a.GetConfigPath(), finalData, 0644)
	return err == nil, err
}

func (a *App) DeleteBarConfig(name string) (bool, error) {
	var fullConfig map[string]interface{}
	data, err := os.ReadFile(a.GetConfigPath())
	if err != nil {
		return false, err
	}

	if err := json.Unmarshal(data, &fullConfig); err != nil {
		return false, err
	}

	list, ok := fullConfig["hopkinsonList"].(map[string]interface{})
	if !ok {
		return false, nil
	}

	delete(list, name)

	finalData, err := json.MarshalIndent(fullConfig, "", "    ")
	if err != nil {
		return false, err
	}

	err = os.WriteFile(a.GetConfigPath(), finalData, 0644)
	return err == nil, err
}

func (app *App) SaveSampleConfig(sample backend.Sample) (bool, error) {
	var fullConfig map[string]interface{}
	data, err := os.ReadFile(app.GetConfigPath())
	if err == nil {
		json.Unmarshal(data, &fullConfig)
	}

	if fullConfig == nil {
		fullConfig = make(map[string]interface{})
	}

	strSample := map[string]string{
		"number":             fmt.Sprintf("%v", sample.Number),
		"name":               sample.Name,
		"material":           sample.Material,
		"shape":              sample.Shape,
		"diameter":           fmt.Sprintf("%v", sample.Diameter),
		"crossSectionWidth":  fmt.Sprintf("%v", sample.CrossSectionWidth),
		"crossSectionLength": fmt.Sprintf("%v", sample.CrossSectionLength),
		"length":             fmt.Sprintf("%v", sample.Length),
		"area":               fmt.Sprintf("%v", sample.Area),
	}

	fullConfig["sample"] = strSample

	finalData, err := json.MarshalIndent(fullConfig, "", "    ")
	if err != nil {
		return false, err
	}

	err = os.WriteFile(app.GetConfigPath(), finalData, 0644)
	if err != nil {
		return false, err
	}

	return true, nil
}

// API
type ShpbData struct {
	IncWave   backend.ShpbSignal `json:"incWave"`
	TransWave backend.ShpbSignal `json:"transWave"`
	Message   string             `json:"message"`
	Success   bool               `json:"success"`
}

func (a *App) SelectWaveFile(title string) (string, error) {
	return runtime.OpenFileDialog(a.ctx, runtime.OpenDialogOptions{Title: title})
}

func (a *App) LoadShpbData(incPath string, transPath string) ShpbData {
	a.ensureTests()

	incData, err := os.ReadFile(incPath)
	if err != nil {
		return ShpbData{Message: "读取入射波文件失败: " + err.Error()}
	}
	transData, err := os.ReadFile(transPath)
	if err != nil {
		return ShpbData{Message: "读取透射波文件失败: " + err.Error()}
	}

	err = a.hopBar.ParseData(strings.TrimPrefix(string(incData), "\uFEFF"), strings.TrimPrefix(string(transData), "\uFEFF"))
	if err != nil {
		return ShpbData{Success: false, Message: "数据加载失败: " + err.Error()}
	}

	// 新数据需要清空之前测试的截取波形、对齐状态与计算结果
	a.hopBar.IncWaveCrop = backend.ShpbSignal{}
	a.hopBar.RefWaveCrop = backend.ShpbSignal{}
	a.hopBar.TransWaveCrop = backend.ShpbSignal{}
	a.hopBar.CropDataStartAndEnd = map[string]*backend.Range{
		"inc":   {Start: 0, End: 0},
		"ref":   {Start: 0, End: 0},
		"trans": {Start: 0, End: 0},
	}
	a.hopBar.CalculateStartTime = 0
	a.hopBar.Result = backend.CalculationResult{}

	if s := a.activeSession(); s != nil {
		s.IncPath = incPath
		s.TransPath = transPath
		s.IncFileName = filepath.Base(incPath)
		s.TransFileName = filepath.Base(transPath)
	}

	// 应用已保存的基线偏移与高频滤波设置
	a.updateProcessedWaves()

	return ShpbData{
		IncWave:   a.hopBar.IncWaveShow,
		TransWave: a.hopBar.TransWaveShow,
		Success:   true,
		Message:   "数据加载完成",
	}
}

type CropData struct {
	Wave     backend.ShpbSignal `json:"Wave"`
	WaveType string             `json:"string"`
	Message  string             `json:"message"`
	Success  bool               `json:"success"`
}

func (a *App) SetWaveRange(waveType string, start float64, end float64) CropData {
	if a.hopBar.CropDataStartAndEnd == nil {
		a.hopBar.CropDataStartAndEnd = make(map[string]*backend.Range)
	}

	getIdx := func(s *backend.ShpbSignal, timeVal float64) int {
		if len(s.X) < 2 {
			return 0
		}
		dt := s.X[1] - s.X[0]
		idx := int(math.Round((timeVal - s.X[0]) / dt))
		if idx < 0 {
			return 0
		}
		if idx >= len(s.X) {
			return len(s.X) - 1
		}
		return idx
	}

	var res *backend.ShpbSignal
	var startIdx int

	switch waveType {
	case "incident", "reflected":
		res = a.hopBar.IncWaveShow.CropSignal(start, end)
		startIdx = getIdx(&a.hopBar.IncWaveShow, start)

		if waveType == "incident" {
			a.hopBar.IncWaveCrop = *res
			a.hopBar.CropDataStartAndEnd["inc"] = &backend.Range{Start: startIdx, End: startIdx + len(res.Y)}
		} else {
			a.hopBar.RefWaveCrop = *res
			a.hopBar.CropDataStartAndEnd["ref"] = &backend.Range{Start: startIdx, End: startIdx + len(res.Y)}
		}

	case "transmitted":
		res = a.hopBar.TransWaveShow.CropSignal(start, end)
		startIdx = getIdx(&a.hopBar.TransWaveShow, start)

		a.hopBar.TransWaveCrop = *res
		a.hopBar.CropDataStartAndEnd["trans"] = &backend.Range{Start: startIdx, End: startIdx + len(res.Y)}

	default:
		return CropData{Message: "无效波形类型", Success: false, WaveType: waveType}
	}

	return CropData{
		Message:  "截取成功并记录起始点",
		Success:  true,
		Wave:     *res,
		WaveType: waveType,
	}
}

func (a *App) SaveSampleDetails(sample backend.Sample) bool {
	if a.hopBar == nil {
		return false
	}
	a.hopBar.Sample = sample
	return true
}

func (a *App) SaveHopkinsonDetails(bar backend.HopkinsonBar) bool {
	if a.hopBar == nil {
		return false
	}
	a.hopBar.Hopkinson = bar
	return true
}

// 基线校准
func (a *App) updateProcessedWaves() {
	// 处理顺序：先按通道各自的高频配置做零相位低通滤波，再做基线校准。
	// 滤波采用零相位实现，不会引入相位滞后，因此不影响后续对齐与计算。
	a.hopBar.UpdateProcessedWaves()
}

// SetFilterConfig 设置单个通道的高频滤波参数并立即重新处理波形
func (a *App) SetFilterConfig(channel string, filterType string, cutoff float64) BaselineData {
	cfg := backend.FilterConfig{Type: filterType, Cutoff: cutoff}

	switch channel {
	case "inc":
		a.hopBar.IncFilter = cfg
	case "trans":
		a.hopBar.TransFilter = cfg
	default:
		return BaselineData{Message: "未知通道", Success: false}
	}

	a.updateProcessedWaves()

	wave := a.hopBar.IncWaveShow
	if channel == "trans" {
		wave = a.hopBar.TransWaveShow
	}
	return BaselineData{
		Wave:     wave,
		WaveType: channel,
		Message:  "滤波已应用",
		Success:  true,
	}
}

type BaselineData struct {
	Wave     backend.ShpbSignal `json:"Wave"`
	WaveType string             `json:"WaveType"`
	Message  string             `json:"Message"`
	Success  bool               `json:"Success"`
}

func (a *App) BaselineCorrection(data map[string]float64) BaselineData {
	offsetIn := data["inc"] - a.hopBar.OffsetINC
	offsetTrans := data["trans"] - a.hopBar.OffsetTRANS

	if offsetIn != 0 {
		a.hopBar.OffsetINC = data["inc"]
		a.updateProcessedWaves()
		return BaselineData{
			Wave:     a.hopBar.IncWaveShow,
			WaveType: "inc",
			Message:  "success",
			Success:  true,
		}
	}

	if offsetTrans != 0 {
		a.hopBar.OffsetTRANS = data["trans"]
		a.updateProcessedWaves()
		return BaselineData{
			Wave:     a.hopBar.TransWaveShow,
			WaveType: "trans",
			Message:  "success",
			Success:  true,
		}
	}
	return BaselineData{}
}

// AutoBaselineResult 自动基线调整结果（两路波形同时返回）
type AutoBaselineResult struct {
	IncWave     backend.ShpbSignal `json:"IncWave"`
	TransWave   backend.ShpbSignal `json:"TransWave"`
	IncOffset   float64            `json:"IncOffset"`
	TransOffset float64            `json:"TransOffset"`
	Message     string             `json:"Message"`
	Success     bool               `json:"Success"`
}

// meanOfFirstN 计算前 n 个采样点的平均值
func meanOfFirstN(values []float64, n int) float64 {
	if len(values) == 0 {
		return 0
	}
	if n > len(values) {
		n = len(values)
	}
	sum := 0.0
	for i := 0; i < n; i++ {
		sum += values[i]
	}
	return sum / float64(n)
}

// AutoBaselineCorrection 取两路曲线前 100 个点的均值作为基线并扣除
func (a *App) AutoBaselineCorrection() AutoBaselineResult {
	if a.hopBar == nil {
		return AutoBaselineResult{Message: "信号处理器未初始化", Success: false}
	}
	if len(a.hopBar.IncWaveShow.Y) == 0 || len(a.hopBar.TransWaveShow.Y) == 0 {
		return AutoBaselineResult{Message: "请先加载波形数据", Success: false}
	}

	const sampleCount = 100
	incMean := meanOfFirstN(a.hopBar.IncWaveShow.Y, sampleCount)
	transMean := meanOfFirstN(a.hopBar.TransWaveShow.Y, sampleCount)

	// 偏移量的单位是 mV，波形数据单位是 V
	a.hopBar.OffsetINC += incMean * 1000.0
	a.hopBar.OffsetTRANS += transMean * 1000.0
	a.updateProcessedWaves()

	return AutoBaselineResult{
		IncWave:     a.hopBar.IncWaveShow,
		TransWave:   a.hopBar.TransWaveShow,
		IncOffset:   a.hopBar.OffsetINC,
		TransOffset: a.hopBar.OffsetTRANS,
		Message:     "自动基线调整完成",
		Success:     true,
	}
}

// 时域对齐
type AlignResult struct {
	Success bool                 `json:"Success"`
	Waves   []backend.ShpbSignal `json:"Waves"` // 顺序：0-入射, 1-反射, 2-透射, 3-计算反射波
	Message string               `json:"Message"`
}

func (a *App) TimeAlign(AlignType string) AlignResult {
	println(AlignType)
	a.ensureTests()

	var alignedWaves []backend.ShpbSignal

	switch AlignType {
	case "peak":
		alignedWaves = a.hopBar.AlignPeak()
	case "time":
		alignedWaves = a.hopBar.AlignTime()
	case "gb":
		alignedWaves = a.hopBar.AlignGB()
	default:
		return AlignResult{
			Success: false,
			Message: "无效的对齐类型",
		}

	}
	if len(alignedWaves) < 4 {
		return AlignResult{
			Success: false,
			Message: "对齐失败：请先截取入射、反射、透射波区间",
		}
	}

	a.hopBar.IncWaveCrop = alignedWaves[0]
	a.hopBar.RefWaveCrop = alignedWaves[1]
	a.hopBar.TransWaveCrop = alignedWaves[2]

	if s := a.activeSession(); s != nil {
		s.AlignType = AlignType
	}

	return AlignResult{
		Success: true,
		Waves:   alignedWaves,
		Message: "三波对齐成功",
	}
}

func (a *App) ManulAlign(data map[string]float64) AlignResult {
	a.ensureTests()
	alignedWaves := a.hopBar.AlignManul(data)
	if alignedWaves == nil || len(alignedWaves) < 4 {
		return AlignResult{
			Success: false,
			Message: "对齐失败：未找到有效峰值",
		}
	}

	a.hopBar.IncWaveCrop = alignedWaves[0]
	a.hopBar.RefWaveCrop = alignedWaves[1]
	a.hopBar.TransWaveCrop = alignedWaves[2]

	if s := a.activeSession(); s != nil {
		s.AlignType = "manual"
		s.ManualOffsets = make(map[string]float64, len(data))
		for k, v := range data {
			s.ManualOffsets[k] = v
		}
	}

	return AlignResult{
		Success: true,
		Waves:   alignedWaves,
		Message: "三波对齐成功",
	}
}

func (a *App) InitSignalProcessor() {
	a.hopBar.CropDataStartAndEnd = make(map[string]*backend.Range)

	a.hopBar.CropDataStartAndEnd["inc"] = &backend.Range{Start: 0, End: 0}
	a.hopBar.CropDataStartAndEnd["ref"] = &backend.Range{Start: 0, End: 0}
	a.hopBar.CropDataStartAndEnd["trans"] = &backend.Range{Start: 0, End: 0}

}

func (a *App) StartCalculate(calcType string, startTime float64) backend.CalculationResult {
	println(calcType)
	a.ensureTests()
	a.hopBar.CalculateStartTime = startTime
	if s := a.activeSession(); s != nil {
		s.CalcType = calcType
	}
	result := a.hopBar.Calculate(calcType)
	return result
}

// 导出默认项目名
const defaultProjectName = "Hopkinson_Project"

// ExportResult 导出结果
type ExportResult struct {
	Success bool   `json:"success"`
	Message string `json:"message"`
	Path    string `json:"path"`
}

// exportTest 参与导出的测试
type exportTest struct {
	Name   string
	Result backend.CalculationResult
}

// hasExportData 判断测试是否有可导出的计算结果或截取波形
func hasExportData(res backend.CalculationResult) bool {
	return len(res.StressTime.X) > 0 ||
		len(res.IncWaveCrop.Y) > 0 ||
		len(res.RefWaveCrop.Y) > 0 ||
		len(res.TransWaveCrop.Y) > 0
}

// sanitizeFileName 清理文件名中的非法字符
func sanitizeFileName(name string) string {
	replacer := strings.NewReplacer(
		`\`, "_", "/", "_", ":", "_", "*", "_", "?", "_",
		`"`, "_", "<", "_", ">", "_", "|", "_", "[", "_", "]", "_",
	)
	name = replacer.Replace(strings.TrimSpace(name))
	name = strings.Trim(name, " .")
	if name == "" {
		name = "test"
	}
	return name
}

// uniqueExportFolder 在目标目录下生成不重名的项目文件夹
func uniqueExportFolder(dir, base string) string {
	folder := filepath.Join(dir, base)
	if _, err := os.Stat(folder); os.IsNotExist(err) {
		return folder
	}
	for i := 2; ; i++ {
		folder = filepath.Join(dir, fmt.Sprintf("%s_%d", base, i))
		if _, err := os.Stat(folder); os.IsNotExist(err) {
			return folder
		}
	}
}

// ExportData 按项目导出全部测试结果：只选择保存位置，随后新建以项目名命名的文件夹
func (a *App) ExportData(format string) ExportResult {
	a.ensureProject()
	a.ensureTests()

	projectBase := sanitizeFileName(a.projectName)

	format = strings.ToLower(strings.TrimSpace(format))
	if format != "csv" && format != "xlsx" && format != "mat" {
		return ExportResult{Message: "不支持的导出格式"}
	}

	dir, err := runtime.OpenDirectoryDialog(a.ctx, runtime.OpenDialogOptions{Title: "选择导出位置"})
	if err != nil {
		return ExportResult{Message: "对话框打开失败"}
	}
	if dir == "" {
		return ExportResult{Message: "cancelled"}
	}

	tests := make([]exportTest, 0, len(a.tests))
	for _, t := range a.tests {
		res := t.Processor.Result
		if hasExportData(res) {
			tests = append(tests, exportTest{Name: t.Name, Result: res})
		}
	}
	if len(tests) == 0 {
		return ExportResult{Message: "没有可导出的数据，请先完成计算或截取波形"}
	}

	folder := uniqueExportFolder(dir, projectBase)
	if err := os.MkdirAll(folder, 0755); err != nil {
		log.Println(err)
		return ExportResult{Message: "创建导出文件夹失败"}
	}

	switch format {
	case "csv":
		// 每个测试单独一个 CSV 文件
		for i, t := range tests {
			fileName := fmt.Sprintf("%02d_%s.csv", i+1, sanitizeFileName(t.Name))
			if err := a.saveAsCSV(filepath.Join(folder, fileName), t.Result); err != nil {
				log.Println(err)
				return ExportResult{Message: "导出 CSV 失败"}
			}
		}
	case "xlsx":
		if err := a.saveAsExcelProject(filepath.Join(folder, projectBase+".xlsx"), tests); err != nil {
			log.Println(err)
			return ExportResult{Message: "导出 Excel 失败"}
		}
	case "mat":
		if err := a.saveAsMatLabProject(filepath.Join(folder, projectBase+".mat"), tests); err != nil {
			log.Println(err)
			return ExportResult{Message: "导出 MATLAB 失败"}
		}
	}

	return ExportResult{Success: true, Message: "导出完成", Path: folder}
}

// 保存为真正的 CSV 格式
func (a *App) saveAsCSV(path string, res backend.CalculationResult) error {
	file, err := os.Create(path)
	if err != nil {
		return err
	}
	defer file.Close()

	// 写入 UTF-8 BOM，防止 Excel 打开 CSV 时乱码
	file.WriteString("\xEF\xBB\xBF")

	writer := csv.NewWriter(file)
	defer writer.Flush()

	type cropInfo struct {
		name string
		x, y []float64
	}
	crops := []cropInfo{
		{"入射波", res.IncWaveCrop.X, res.IncWaveCrop.Y},
		{"反射波", res.RefWaveCrop.X, res.RefWaveCrop.Y},
		{"透射波", res.TransWaveCrop.X, res.TransWaveCrop.Y},
	}

	// 所有数据的表头放在同一行，数值按各自的列并排输出。
	headers := []string{
		"时间 (s)", "工程应变", "工程应变率 (1/s)", "工程应力 (MPa)",
		"真应变", "真应变率 (1/s)", "真应力 (MPa)",
	}
	for _, c := range crops {
		headers = append(headers, c.name+" 时间 (s)", c.name+" 幅值 (V)")
	}
	writer.Write(headers)

	hasCalc := len(res.StressTime.X) > 0
	maxLen := 0
	if hasCalc {
		maxLen = len(res.StressTime.X)
	}
	for _, c := range crops {
		if len(c.x) > maxLen {
			maxLen = len(c.x)
		}
	}
	for i := 0; i < maxLen; i++ {
		row := make([]string, 0, len(headers))
		if hasCalc && i < len(res.StressTime.X) {
			row = append(row,
				fmt.Sprintf("%.8f", res.StrainTime.X[i]),
				fmt.Sprintf("%.8f", res.StrainTime.Y[i]),
				fmt.Sprintf("%.8f", res.StrainRateTime.Y[i]),
				fmt.Sprintf("%.8f", res.StressTime.Y[i]),
				fmt.Sprintf("%.8f", res.TrueStrainTime.Y[i]),
				fmt.Sprintf("%.8f", res.TrueStrainRateTime.Y[i]),
				fmt.Sprintf("%.8f", res.TrueStressTime.Y[i]),
			)
		} else {
			row = append(row, "", "", "", "", "", "", "")
		}
		for _, c := range crops {
			if i < len(c.x) {
				row = append(row, fmt.Sprintf("%.8f", c.x[i]), fmt.Sprintf("%.8f", c.y[i]))
			} else {
				row = append(row, "", "")
			}
		}
		writer.Write(row)
	}

	return nil
}

// excelSheetName 生成合法且不重复的工作表名（Excel 限制 31 个字符）
func excelSheetName(index int, name string) string {
	base := fmt.Sprintf("%02d_%s", index, sanitizeFileName(name))
	runes := []rune(base)
	if len(runes) > 31 {
		runes = runes[:31]
	}
	return string(runes)
}

// saveAsExcelProject 保存为 Excel：一个文件多个工作表，每个测试一个工作表
func (a *App) saveAsExcelProject(path string, tests []exportTest) error {
	f := excelize.NewFile()
	defer f.Close()

	for i, t := range tests {
		sheet := excelSheetName(i+1, t.Name)
		if i == 0 {
			if err := f.SetSheetName("Sheet1", sheet); err != nil {
				return err
			}
		} else {
			if _, err := f.NewSheet(sheet); err != nil {
				return err
			}
		}
		if err := writeExcelSheet(f, sheet, t.Result); err != nil {
			return err
		}
	}

	return f.SaveAs(path)
}

// writeExcelSheet 将单个测试的计算结果与截取波形写入指定工作表
func writeExcelSheet(f *excelize.File, sheet string, res backend.CalculationResult) error {
	if len(res.StressTime.X) > 0 && (len(res.StrainTime.X) < len(res.StressTime.X) || len(res.StrainTime.Y) < len(res.StressTime.X) || len(res.StrainRateTime.Y) < len(res.StressTime.X) || len(res.StressTime.Y) < len(res.StressTime.X) || len(res.TrueStrainTime.Y) < len(res.StressTime.X) || len(res.TrueStrainRateTime.Y) < len(res.StressTime.X) || len(res.TrueStressTime.Y) < len(res.StressTime.X)) {
		return fmt.Errorf("inconsistent time-history data lengths")
	}
	if len(res.StressStrain.X) > 0 && (len(res.StressStrain.Y) < len(res.StressStrain.X) || len(res.TrueStressStrain.X) < len(res.StressStrain.X) || len(res.TrueStressStrain.Y) < len(res.StressStrain.X)) {
		return fmt.Errorf("inconsistent stress-strain data lengths")
	}

	sw, err := f.NewStreamWriter(sheet)
	if err != nil {
		return err
	}

	type cropInfo struct {
		name string
		x, y []float64
	}
	crops := []cropInfo{
		{"入射波", res.IncWaveCrop.X, res.IncWaveCrop.Y},
		{"反射波", res.RefWaveCrop.X, res.RefWaveCrop.Y},
		{"透射波", res.TransWaveCrop.X, res.TransWaveCrop.Y},
	}
	headers := []interface{}{
		"时间 (s)", "工程应变", "工程应变率 (1/s)", "工程应力 (MPa)",
		"真应变", "真应变率 (1/s)", "真应力 (MPa)",
	}
	for _, c := range crops {
		headers = append(headers, c.name+" 时间 (s)", c.name+" 幅值 (V)")
	}
	if len(res.StressTime.X) == 0 {
		headers = headers[7:]
	}
	if err := sw.SetRow("A1", headers); err != nil {
		return err
	}

	maxLen := len(res.StressTime.X)
	for _, c := range crops {
		if len(c.x) > maxLen {
			maxLen = len(c.x)
		}
	}
	for i := 0; i < maxLen; i++ {
		vals := make([]interface{}, 0, len(headers))
		if len(res.StressTime.X) > 0 {
			if i < len(res.StressTime.X) {
				vals = append(vals, res.StrainTime.X[i], res.StrainTime.Y[i], res.StrainRateTime.Y[i], res.StressTime.Y[i], res.TrueStrainTime.Y[i], res.TrueStrainRateTime.Y[i], res.TrueStressTime.Y[i])
			} else {
				vals = append(vals, "", "", "", "", "", "", "")
			}
		}
		for _, c := range crops {
			if i < len(c.x) {
				vals = append(vals, c.x[i], c.y[i])
			} else {
				vals = append(vals, "", "")
			}
		}
		cell, _ := excelize.CoordinatesToCellName(1, i+2)
		if err := sw.SetRow(cell, vals); err != nil {
			return err
		}
	}
	return sw.Flush()
}

// saveAsMatLabProject 保存为 MATLAB：一个 .mat 文件内以多个变量存放各测试数据
func (a *App) saveAsMatLabProject(path string, tests []exportTest) error {
	file, err := os.Create(path)
	if err != nil {
		return err
	}
	defer file.Close()

	if err := writeMatlabHeader(file); err != nil {
		return err
	}

	for i, t := range tests {
		varName := fmt.Sprintf("test_%02d", i+1)
		if err := writeMatlabResult(file, varName, t.Result); err != nil {
			return err
		}
	}
	return nil
}

// writeMatlabResult 将单个测试结果写为一个 MATLAB 变量
func writeMatlabResult(file *os.File, name string, res backend.CalculationResult) error {
	hasCalc := len(res.StressTime.X) > 0
	timeData := res.StrainTime.X

	type cropInfo struct {
		name string
		x, y []float64
	}
	crops := []cropInfo{
		{"inc_wave", res.IncWaveCrop.X, res.IncWaveCrop.Y},
		{"ref_wave", res.RefWaveCrop.X, res.RefWaveCrop.Y},
		{"trans_wave", res.TransWaveCrop.X, res.TransWaveCrop.Y},
	}
	maxLen := len(res.StressTime.X)
	for _, c := range crops {
		if len(c.x) > maxLen {
			maxLen = len(c.x)
		}
	}
	columns := [][]float64{}
	if hasCalc {
		columns = append(columns, timeData, res.StrainTime.Y, res.StrainRateTime.Y, res.StressTime.Y, res.TrueStrainTime.Y, res.TrueStrainRateTime.Y, res.TrueStressTime.Y)
	}
	for _, c := range crops {
		columns = append(columns, c.x, c.y)
	}
	matrix := make([]float64, 0, maxLen*len(columns))
	for _, column := range columns {
		for row := 0; row < maxLen; row++ {
			if row < len(column) {
				matrix = append(matrix, column[row])
			} else {
				matrix = append(matrix, math.NaN())
			}
		}
	}
	if maxLen > 0 {
		if err := writeMatlabDoubleMatrix(file, name, maxLen, len(columns), matrix); err != nil {
			return err
		}
	}

	return nil
}

func writeMatlabHeader(file *os.File) error {
	description := fmt.Sprintf("MATLAB 5.0 MAT-file, Created by Hopkinson Decoder on %s", time.Now().Format(time.RFC3339))
	header := make([]byte, 128)
	copy(header[:116], []byte(description))
	header[124] = 0
	header[125] = 1
	header[126] = 'I'
	header[127] = 'M'
	_, err := file.Write(header)
	return err
}

func writeMatlabDoubleMatrix(file *os.File, name string, rows int, cols int, data []float64) error {
	if rows < 0 || cols < 0 || len(data) != rows*cols {
		return fmt.Errorf("invalid MATLAB matrix %q dimensions", name)
	}

	var payload bytes.Buffer

	writeMatlabDataElement(&payload, miUINT32, []uint32{mxDOUBLE_CLASS, 0})
	writeMatlabDataElement(&payload, miINT32, []int32{int32(rows), int32(cols)})
	writeMatlabDataElement(&payload, miINT8, []byte(name))
	writeMatlabDataElement(&payload, miDOUBLE, data)

	matrixBytes := payload.Bytes()
	if err := binary.Write(file, binary.LittleEndian, uint32(miMATRIX)); err != nil {
		return err
	}
	if err := binary.Write(file, binary.LittleEndian, uint32(len(matrixBytes))); err != nil {
		return err
	}
	_, err := file.Write(matrixBytes)
	return err
}

func writeMatlabDataElement[T byte | int32 | uint32 | float64](builder *bytes.Buffer, dataType uint32, values []T) {
	var raw bytes.Buffer
	for _, value := range values {
		_ = binary.Write(&raw, binary.LittleEndian, value)
	}

	data := raw.Bytes()
	_ = binary.Write(builder, binary.LittleEndian, dataType)
	_ = binary.Write(builder, binary.LittleEndian, uint32(len(data)))
	builder.Write(data)
	writeMatlabPadding(builder, len(data))
}

func writeMatlabPadding(builder *bytes.Buffer, size int) {
	for i := 0; i < (8-size%8)%8; i++ {
		builder.WriteByte(0)
	}
}

func interleaveColumns(columns ...[]float64) []float64 {
	if len(columns) == 0 {
		return nil
	}

	rows := len(columns[0])
	data := make([]float64, 0, rows*len(columns))
	for _, column := range columns {
		if len(column) < rows {
			rows = len(column)
		}
	}

	for col := 0; col < len(columns); col++ {
		for row := 0; row < rows; row++ {
			data = append(data, columns[col][row])
		}
	}
	return data
}

const (
	miINT8         = 1
	miUINT32       = 6
	miINT32        = 5
	miDOUBLE       = 9
	miMATRIX       = 14
	mxDOUBLE_CLASS = 6
)

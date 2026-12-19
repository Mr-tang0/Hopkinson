package main

import (
	"fmt"
	"strconv"
	"strings"

	"Hopkinson_Decoder/backend"
)

// TestSession 一个独立的测试会话，保存该测试的全部波形与参数
type TestSession struct {
	ID        string
	Name      string
	Processor *backend.SignalProcessor

	//原始数据文件
	IncPath       string
	TransPath     string
	IncFileName   string
	TransFileName string

	//对齐方式与手动偏移
	AlignType     string
	ManualOffsets map[string]float64

	//计算方法
	CalcType string
}

// TestInfo 测试会话摘要，供左侧列表与界面回填使用
type TestInfo struct {
	ID                 string               `json:"id"`
	Name               string               `json:"name"`
	IncFileName        string               `json:"incFileName"`
	TransFileName      string               `json:"transFileName"`
	IncPath            string               `json:"incPath"`
	TransPath          string               `json:"transPath"`
	IncFilter          backend.FilterConfig `json:"incFilter"`
	TransFilter        backend.FilterConfig `json:"transFilter"`
	OffsetINC          float64              `json:"offsetInc"`
	OffsetTRANS        float64              `json:"offsetTrans"`
	AlignType          string               `json:"alignType"`
	ManualOffsets      map[string]float64   `json:"manualOffsets"`
	CalcType           string               `json:"calcType"`
	CalculateStartTime float64              `json:"calculateStartTime"`
	HasData            bool                 `json:"hasData"`
	HasCrops           bool                 `json:"hasCrops"`
	HasResult          bool                 `json:"hasResult"`
	Sample             backend.Sample       `json:"sample"`
	Hopkinson          backend.HopkinsonBar `json:"hopkinson"`
}

// TestState 切换到某个测试时需要回填给界面的完整状态
type TestState struct {
	Info         TestInfo                  `json:"info"`
	IncWave      backend.ShpbSignal        `json:"incWave"`
	TransWave    backend.ShpbSignal        `json:"transWave"`
	HasAligned   bool                      `json:"hasAligned"`
	AlignedWaves []backend.ShpbSignal      `json:"alignedWaves"`
	Result       backend.CalculationResult `json:"result"`
}

func newTestSession(id, name string) *TestSession {
	return &TestSession{
		ID:            id,
		Name:          name,
		Processor:     backend.NewSignalProcessor(),
		AlignType:     "gb",
		ManualOffsets: map[string]float64{},
		CalcType:      "incAndTrans",
	}
}

// Info 生成测试摘要
func (s *TestSession) Info() TestInfo {
	sp := s.Processor
	offsets := s.ManualOffsets
	if offsets == nil {
		offsets = map[string]float64{}
	}
	return TestInfo{
		ID:                 s.ID,
		Name:               s.Name,
		IncFileName:        s.IncFileName,
		TransFileName:      s.TransFileName,
		IncPath:            s.IncPath,
		TransPath:          s.TransPath,
		IncFilter:          sp.IncFilter,
		TransFilter:        sp.TransFilter,
		OffsetINC:          sp.OffsetINC,
		OffsetTRANS:        sp.OffsetTRANS,
		AlignType:          s.AlignType,
		ManualOffsets:      offsets,
		CalcType:           s.CalcType,
		CalculateStartTime: sp.CalculateStartTime,
		HasData:            len(sp.IncWaveShow.Y) > 0 && len(sp.TransWaveShow.Y) > 0,
		HasCrops:           len(sp.IncWaveCrop.Y) > 0 && len(sp.TransWaveCrop.Y) > 0,
		HasResult:          len(sp.Result.StressTime.X) > 0,
		Sample:             sp.Sample,
		Hopkinson:          sp.Hopkinson,
	}
}

// State 生成切换测试所需的完整状态
func (s *TestSession) State() TestState {
	sp := s.Processor
	state := TestState{
		Info:      s.Info(),
		IncWave:   sp.IncWaveShow,
		TransWave: sp.TransWaveShow,
		Result:    sp.Result,
	}
	if len(sp.IncWaveCrop.Y) > 0 && len(sp.TransWaveCrop.Y) > 0 {
		state.HasAligned = true
		calculatedRef := backend.ShpbSignal{
			X: append([]float64{}, sp.IncWaveCrop.X...),
			Y: make([]float64, len(sp.IncWaveCrop.Y)),
		}
		for i := range calculatedRef.Y {
			if i < len(sp.TransWaveCrop.Y) {
				calculatedRef.Y[i] = sp.TransWaveCrop.Y[i] - sp.IncWaveCrop.Y[i]
			}
		}
		state.AlignedWaves = []backend.ShpbSignal{
			sp.IncWaveCrop, sp.RefWaveCrop, sp.TransWaveCrop, calculatedRef,
		}
	}
	return state
}

// resetWaves 清空该测试的原始数据、截取波形与计算结果，保留参数
func (s *TestSession) resetWaves() {
	sp := s.Processor
	sp.IncWave = backend.ShpbSignal{X: []float64{}, Y: []float64{}}
	sp.TransWave = backend.ShpbSignal{X: []float64{}, Y: []float64{}}
	sp.IncWaveShow = backend.ShpbSignal{X: []float64{}, Y: []float64{}}
	sp.TransWaveShow = backend.ShpbSignal{X: []float64{}, Y: []float64{}}
	sp.IncWaveCrop = backend.ShpbSignal{}
	sp.RefWaveCrop = backend.ShpbSignal{}
	sp.TransWaveCrop = backend.ShpbSignal{}
	sp.CropDataStartAndEnd = map[string]*backend.Range{
		"inc":   {Start: 0, End: 0},
		"ref":   {Start: 0, End: 0},
		"trans": {Start: 0, End: 0},
	}
	sp.CalculateStartTime = 0
	sp.Result = backend.CalculationResult{}
	s.IncPath = ""
	s.TransPath = ""
	s.IncFileName = ""
	s.TransFileName = ""
}

// ---------- App 侧测试会话管理 ----------

func (a *App) activeSession() *TestSession {
	for _, t := range a.tests {
		if t.ID == a.activeID {
			return t
		}
	}
	return nil
}

func (a *App) syncActive() {
	if s := a.activeSession(); s != nil {
		a.hopBar = s.Processor
	}
}

func (a *App) ensureTests() {
	if len(a.tests) == 0 {
		a.testSeq++
		s := newTestSession(fmt.Sprintf("t%d", a.testSeq), fmt.Sprintf("测试 %d", a.testSeq))
		a.tests = append(a.tests, s)
		a.activeID = s.ID
	}
	a.syncActive()
}

func (a *App) maxTestSeq() int {
	max := 0
	for _, t := range a.tests {
		n, err := strconv.Atoi(strings.TrimPrefix(t.ID, "t"))
		if err == nil && n > max {
			max = n
		}
	}
	return max
}

// RenameTest 重命名指定测试
func (a *App) RenameTest(id string, name string) []TestInfo {
	a.ensureTests()
	name = strings.TrimSpace(name)
	if name == "" {
		return a.ListTests()
	}
	for _, t := range a.tests {
		if t.ID == id {
			t.Name = name
			break
		}
	}
	return a.ListTests()
}

// ListTests 返回所有测试的摘要
func (a *App) ListTests() []TestInfo {
	a.ensureTests()
	res := make([]TestInfo, 0, len(a.tests))
	for _, t := range a.tests {
		res = append(res, t.Info())
	}
	return res
}

// NewTest 新建测试，复制当前测试的杆、样品、滤波、基线参数
func (a *App) NewTest() TestState {
	a.ensureTests()
	current := a.activeSession()

	a.testSeq++
	s := newTestSession(fmt.Sprintf("t%d", a.testSeq), fmt.Sprintf("测试 %d", a.testSeq))
	if current != nil {
		s.Processor.Hopkinson = current.Processor.Hopkinson
		s.Processor.Sample = current.Processor.Sample
		s.Processor.IncFilter = current.Processor.IncFilter
		s.Processor.TransFilter = current.Processor.TransFilter
		s.Processor.OffsetINC = current.Processor.OffsetINC
		s.Processor.OffsetTRANS = current.Processor.OffsetTRANS
		s.AlignType = current.AlignType
		s.CalcType = current.CalcType
	}

	a.tests = append(a.tests, s)
	a.activeID = s.ID
	a.syncActive()
	return s.State()
}

// SelectTest 切换到指定测试
func (a *App) SelectTest(id string) TestState {
	a.ensureTests()
	for _, t := range a.tests {
		if t.ID == id {
			a.activeID = id
			a.syncActive()
			return t.State()
		}
	}
	return a.activeSession().State()
}

// DeleteTest 删除指定测试，仅剩一个测试时改为清空该测试
func (a *App) DeleteTest(id string) []TestInfo {
	a.ensureTests()
	if len(a.tests) <= 1 {
		if len(a.tests) == 1 && a.tests[0].ID == id {
			a.tests[0].resetWaves()
			a.activeID = a.tests[0].ID
			a.syncActive()
		}
		return a.ListTests()
	}

	removed := false
	next := make([]*TestSession, 0, len(a.tests)-1)
	for _, t := range a.tests {
		if t.ID == id {
			removed = true
			continue
		}
		next = append(next, t)
	}
	if removed {
		a.tests = next
		if a.activeID == id {
			a.activeID = a.tests[0].ID
		}
		a.syncActive()
	}
	return a.ListTests()
}

// GetAllTestResults 返回所有测试的计算结果，用于结果曲线对照
func (a *App) GetAllTestResults() map[string]backend.CalculationResult {
	res := make(map[string]backend.CalculationResult, len(a.tests))
	for _, t := range a.tests {
		res[t.ID] = t.Processor.Result
	}
	return res
}

package main

import (
	"bytes"
	"compress/gzip"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"os"
	"path/filepath"
	"strings"
	"time"

	"Hopkinson_Decoder/backend"

	"github.com/wailsapp/wails/v2/pkg/runtime"
)

const projectVersion = 1

// projectFile 项目文件内容（gzip 压缩的 JSON）
type projectFile struct {
	Version      int           `json:"version"`
	Name         string        `json:"name"`
	SavedAt      string        `json:"savedAt"`
	ActiveTestID string        `json:"activeTestId"`
	Tests        []projectTest `json:"tests"`
}

// ProjectInfo 项目名称与保存位置
type ProjectInfo struct {
	Name  string `json:"name"`
	Path  string `json:"path"`
	Saved bool   `json:"saved"`
}

// ensureProject 保证项目名称已初始化
func (a *App) ensureProject() {
	if strings.TrimSpace(a.projectName) == "" {
		a.projectName = defaultProjectName
	}
}

// GetProjectInfo 返回项目名称、保存路径与是否已保存
func (a *App) GetProjectInfo() ProjectInfo {
	a.ensureProject()
	return ProjectInfo{Name: a.projectName, Path: a.projectPath, Saved: a.projectPath != ""}
}

// RenameProject 修改项目名称
func (a *App) RenameProject(name string) ProjectInfo {
	a.ensureProject()
	name = strings.TrimSpace(name)
	if name != "" {
		a.projectName = name
	}
	return a.GetProjectInfo()
}

// projectTest 单个测试的完整快照
type projectTest struct {
	ID            string `json:"id"`
	Name          string `json:"name"`
	IncPath       string `json:"incPath"`
	TransPath     string `json:"transPath"`
	IncFileName   string `json:"incFileName"`
	TransFileName string `json:"transFileName"`

	IncWave   backend.ShpbSignal `json:"incWave"`
	TransWave backend.ShpbSignal `json:"transWave"`

	Hopkinson   backend.HopkinsonBar `json:"hopkinson"`
	Sample      backend.Sample       `json:"sample"`
	IncFilter   backend.FilterConfig `json:"incFilter"`
	TransFilter backend.FilterConfig `json:"transFilter"`
	OffsetINC   float64              `json:"offsetInc"`
	OffsetTRANS float64              `json:"offsetTrans"`

	IncWaveCrop         backend.ShpbSignal        `json:"incWaveCrop"`
	RefWaveCrop         backend.ShpbSignal        `json:"refWaveCrop"`
	TransWaveCrop       backend.ShpbSignal        `json:"transWaveCrop"`
	CropDataStartAndEnd map[string]*backend.Range `json:"cropDataStartAndEnd"`
	CalculateStartTime  float64                   `json:"calculateStartTime"`

	AlignType     string             `json:"alignType"`
	ManualOffsets map[string]float64 `json:"manualOffsets"`
	CalcType      string             `json:"calcType"`
}

// ProjectOpenResult 打开项目后的完整测试状态
type ProjectOpenResult struct {
	Success      bool        `json:"success"`
	Message      string      `json:"message"`
	ProjectName  string      `json:"projectName"`
	ActiveTestID string      `json:"activeTestId"`
	Tests        []TestState `json:"tests"`
}

func snapshotTest(s *TestSession) projectTest {
	sp := s.Processor
	offsets := s.ManualOffsets
	if offsets == nil {
		offsets = map[string]float64{}
	}
	crops := sp.CropDataStartAndEnd
	if crops == nil {
		crops = map[string]*backend.Range{}
	}
	return projectTest{
		ID:                  s.ID,
		Name:                s.Name,
		IncPath:             s.IncPath,
		TransPath:           s.TransPath,
		IncFileName:         s.IncFileName,
		TransFileName:       s.TransFileName,
		IncWave:             sp.IncWave,
		TransWave:           sp.TransWave,
		Hopkinson:           sp.Hopkinson,
		Sample:              sp.Sample,
		IncFilter:           sp.IncFilter,
		TransFilter:         sp.TransFilter,
		OffsetINC:           sp.OffsetINC,
		OffsetTRANS:         sp.OffsetTRANS,
		IncWaveCrop:         sp.IncWaveCrop,
		RefWaveCrop:         sp.RefWaveCrop,
		TransWaveCrop:       sp.TransWaveCrop,
		CropDataStartAndEnd: crops,
		CalculateStartTime:  sp.CalculateStartTime,
		AlignType:           s.AlignType,
		ManualOffsets:       offsets,
		CalcType:            s.CalcType,
	}
}

func restoreTest(pt projectTest) *TestSession {
	s := newTestSession(pt.ID, pt.Name)
	sp := s.Processor

	s.IncPath = pt.IncPath
	s.TransPath = pt.TransPath
	s.IncFileName = pt.IncFileName
	s.TransFileName = pt.TransFileName

	sp.IncWave = pt.IncWave
	sp.TransWave = pt.TransWave
	sp.Hopkinson = pt.Hopkinson
	sp.Sample = pt.Sample
	sp.IncFilter = pt.IncFilter
	sp.TransFilter = pt.TransFilter
	if sp.IncFilter.Type == "" {
		sp.IncFilter.Type = "none"
	}
	if sp.TransFilter.Type == "" {
		sp.TransFilter.Type = "none"
	}
	sp.OffsetINC = pt.OffsetINC
	sp.OffsetTRANS = pt.OffsetTRANS
	sp.IncWaveCrop = pt.IncWaveCrop
	sp.RefWaveCrop = pt.RefWaveCrop
	sp.TransWaveCrop = pt.TransWaveCrop
	sp.CropDataStartAndEnd = pt.CropDataStartAndEnd
	if sp.CropDataStartAndEnd == nil {
		sp.CropDataStartAndEnd = make(map[string]*backend.Range)
	}
	for _, key := range []string{"inc", "ref", "trans"} {
		if sp.CropDataStartAndEnd[key] == nil {
			sp.CropDataStartAndEnd[key] = &backend.Range{}
		}
	}
	sp.CalculateStartTime = pt.CalculateStartTime

	if pt.AlignType != "" {
		s.AlignType = pt.AlignType
	}
	if pt.ManualOffsets != nil {
		s.ManualOffsets = pt.ManualOffsets
	}
	if pt.CalcType != "" {
		s.CalcType = pt.CalcType
	}

	// 重放滤波与基线处理
	sp.UpdateProcessedWaves()

	// 重新计算，恢复结果曲线
	if len(sp.IncWaveCrop.Y) > 0 && len(sp.TransWaveCrop.Y) > 0 && s.CalcType != "" {
		sp.Calculate(s.CalcType)
	}

	return s
}

func writeProjectFile(path string, pf projectFile) error {
	file, err := os.Create(path)
	if err != nil {
		return err
	}
	defer file.Close()

	gz := gzip.NewWriter(file)
	encoder := json.NewEncoder(gz)
	if err := encoder.Encode(pf); err != nil {
		return err
	}
	return gz.Close()
}

func readProjectFile(path string) (projectFile, error) {
	var pf projectFile
	file, err := os.Open(path)
	if err != nil {
		return pf, err
	}
	defer file.Close()

	gz, err := gzip.NewReader(file)
	if err != nil {
		return pf, err
	}
	defer gz.Close()

	data, err := io.ReadAll(gz)
	if err != nil {
		return pf, err
	}
	if err := json.Unmarshal(data, &pf); err != nil {
		return pf, err
	}
	if pf.Version > projectVersion {
		return pf, fmt.Errorf("项目文件版本过高，请升级软件后再打开")
	}
	return pf, nil
}

// SaveProject 保存全部测试（原始数据与参数）到一个项目文件
// 新项目先选择保存路径；已保存过的项目直接覆盖原文件，项目名变化时同步重命名文件
func (a *App) SaveProject() string {
	a.ensureProject()
	a.ensureTests()

	filePath := a.projectPath
	renamed := false
	if filePath == "" {
		path, err := runtime.SaveFileDialog(a.ctx, runtime.SaveDialogOptions{
			Title:           "保存项目",
			DefaultFilename: sanitizeFileName(a.projectName) + ".hproj",
			Filters: []runtime.FileFilter{
				{DisplayName: "Hopkinson 项目文件 (*.hproj)", Pattern: "*.hproj"},
			},
		})
		if err != nil {
			return "error: 对话框打开失败"
		}
		if path == "" {
			return "cancelled"
		}
		if filepath.Ext(path) == "" {
			path += ".hproj"
		}
		filePath = path
	} else {
		// 项目名修改后，用新的项目名重命名已保存的项目文件
		desired := sanitizeFileName(a.projectName) + ".hproj"
		if !strings.EqualFold(filepath.Base(filePath), desired) {
			filePath = uniqueFilePath(filepath.Join(filepath.Dir(filePath), desired))
			renamed = true
		}
	}

	pf := projectFile{
		Version:      projectVersion,
		Name:         a.projectName,
		SavedAt:      time.Now().Format(time.RFC3339),
		ActiveTestID: a.activeID,
	}
	for _, t := range a.tests {
		pf.Tests = append(pf.Tests, snapshotTest(t))
	}

	if err := writeProjectFile(filePath, pf); err != nil {
		log.Println(err)
		return "error: 保存项目失败"
	}
	if renamed {
		if err := os.Remove(a.projectPath); err != nil {
			log.Println(err)
		}
	}
	a.projectPath = filePath
	a.savedSnapshot, _ = a.projectSnapshot()
	return filePath
}

// uniqueFilePath 目标文件已存在时追加序号
func uniqueFilePath(path string) string {
	if _, err := os.Stat(path); os.IsNotExist(err) {
		return path
	}
	ext := filepath.Ext(path)
	base := strings.TrimSuffix(path, ext)
	for i := 2; ; i++ {
		candidate := fmt.Sprintf("%s_%d%s", base, i, ext)
		if _, err := os.Stat(candidate); os.IsNotExist(err) {
			return candidate
		}
	}
}

// projectSnapshot 生成用于判断是否有未保存修改的快照（不含活动测试与保存时间）
func (a *App) projectSnapshot() ([]byte, error) {
	pf := projectFile{
		Version: projectVersion,
		Name:    a.projectName,
	}
	for _, t := range a.tests {
		pf.Tests = append(pf.Tests, snapshotTest(t))
	}
	return json.Marshal(pf)
}

// hasUnsavedChanges 判断项目是否有未保存的内容
func (a *App) hasUnsavedChanges() bool {
	current, err := a.projectSnapshot()
	if err != nil {
		return true
	}
	if a.projectPath == "" {
		return !bytes.Equal(current, a.initialSnapshot)
	}
	return !bytes.Equal(current, a.savedSnapshot)
}

// beforeClose 关闭软件前提醒保存未保存的项目改动
func (a *App) beforeClose(ctx context.Context) bool {
	if a.skipClosePrompt {
		return true
	}
	if !a.hasUnsavedChanges() {
		return true
	}
	selection, err := runtime.MessageDialog(ctx, runtime.MessageDialogOptions{
		Type:          runtime.QuestionDialog,
		Title:         "保存项目",
		Message:       "当前项目有未保存的修改，是否保存后退出？",
		Buttons:       []string{"保存并退出", "不保存", "取消"},
		DefaultButton: "保存并退出",
		CancelButton:  "取消",
	})
	if err != nil {
		log.Println(err)
		return true
	}
	switch selection {
	case "保存并退出":
		result := a.SaveProject()
		if result == "cancelled" || strings.HasPrefix(result, "error") {
			return false
		}
		return true
	case "不保存":
		return true
	default:
		return false
	}
}

// OpenProject 打开项目文件并恢复所有测试
func (a *App) OpenProject() ProjectOpenResult {
	filePath, err := runtime.OpenFileDialog(a.ctx, runtime.OpenDialogOptions{
		Title: "打开项目",
		Filters: []runtime.FileFilter{
			{DisplayName: "Hopkinson 项目文件 (*.hproj)", Pattern: "*.hproj"},
		},
	})
	if err != nil {
		return ProjectOpenResult{Message: "对话框打开失败"}
	}
	if filePath == "" {
		return ProjectOpenResult{Message: "cancelled"}
	}

	pf, err := readProjectFile(filePath)
	if err != nil {
		log.Println(err)
		return ProjectOpenResult{Message: "打开项目失败: " + err.Error()}
	}
	if len(pf.Tests) == 0 {
		return ProjectOpenResult{Message: "项目中没有任何测试数据"}
	}

	tests := make([]*TestSession, 0, len(pf.Tests))
	for _, pt := range pf.Tests {
		tests = append(tests, restoreTest(pt))
	}

	a.tests = tests
	a.testSeq = a.maxTestSeq()
	a.activeID = pf.ActiveTestID
	if a.activeSession() == nil {
		a.activeID = a.tests[0].ID
	}
	a.syncActive()

	a.projectPath = filePath
	a.projectName = strings.TrimSpace(pf.Name)
	if a.projectName == "" {
		a.projectName = strings.TrimSuffix(filepath.Base(filePath), filepath.Ext(filePath))
	}
	a.savedSnapshot, _ = a.projectSnapshot()

	states := make([]TestState, 0, len(a.tests))
	for _, t := range a.tests {
		states = append(states, t.State())
	}

	return ProjectOpenResult{
		Success:      true,
		Message:      "项目已打开",
		ProjectName:  a.projectName,
		ActiveTestID: a.activeID,
		Tests:        states,
	}
}

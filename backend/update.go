/*
 * @Author: tang
 * @Date: 2026-05-23
 * @GitHub: Mr-tang0/CTSystem
 * @Description: 更新服务模块，负责从GitHub获取版本更新信息
 */
package backend

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

//此文件为获取更新信息的接口

type UpdateService struct {
	cachedRelease *GitHubRelease
	cancel        context.CancelFunc
	mu            sync.Mutex
}

type GitHubRelease struct {
	TagName string `json:"tag_name"`
	HTMLURL string `json:"html_url"`
	Assets  []struct {
		Name               string `json:"name"`
		BrowserDownloadURL string `json:"browser_download_url"`
	} `json:"assets"`
}

type UpdateResult struct {
	CurrentVersion string `json:"currentVersion"`
	LatestVersion  string `json:"latestVersion"`
	DownloadURL    string `json:"downloadUrl"`
}

func (u *UpdateService) GetUpdateInfo() (UpdateResult, error) {
	path := "update.json"
	appJson, err := os.ReadFile(path)
	if err != nil {
		fmt.Printf("读取文件失败: %v\n", err)
		return UpdateResult{}, err
	}

	var appInfo struct {
		Name    string `json:"name"`
		Version string `json:"version"`
		URL     string `json:"url"`
	}
	err = json.Unmarshal(appJson, &appInfo)
	if err != nil {
		return UpdateResult{}, err
	}

	release, err := u.fetchRelease(appInfo.URL)
	if err != nil {
		fmt.Printf("获取最新发布信息失败: %v\n", err)
		return UpdateResult{}, errors.New("获取最新发布信息失败")
	}

	u.cachedRelease = &release

	println("当前版本:", appInfo.Version)
	println("最新版本:", release.TagName)

	if compareVersions(appInfo.Version, release.TagName) >= 0 {
		return UpdateResult{}, errors.New("当前版本已经是最新版")
	}

	downloadUrl := release.HTMLURL
	if len(release.Assets) > 0 {
		downloadUrl = release.Assets[0].BrowserDownloadURL
	}

	return UpdateResult{
		CurrentVersion: appInfo.Version,
		LatestVersion:  release.TagName,
		DownloadURL:    downloadUrl,
	}, nil
}

// releaseAPIProxies 直连 GitHub API 被限流或不可达时依次尝试的加速源
// 仅保留实测可代理 api.github.com 的加速源
var releaseAPIProxies = []string{
	"https://gh-proxy.com/",
	"https://tvv.tw/",
	"https://xsadwsd.kdns.fr/",
}

// fetchRelease 直连优先，失败后自动切换加速源获取最新发布信息
func (u *UpdateService) fetchRelease(apiURL string) (GitHubRelease, error) {
	targets := make([]string, 0, len(releaseAPIProxies)+1)
	targets = append(targets, apiURL)
	for _, prefix := range releaseAPIProxies {
		targets = append(targets, prefix+apiURL)
	}

	var lastErr error
	for _, target := range targets {
		release, err := requestRelease(target)
		if err == nil {
			fmt.Printf("更新信息获取成功: %s\n", target)
			return release, nil
		}
		fmt.Printf("更新信息获取失败(%s): %v\n", target, err)
		lastErr = err
	}
	return GitHubRelease{}, lastErr
}

func requestRelease(target string) (GitHubRelease, error) {
	client := &http.Client{Timeout: 8 * time.Second}
	resp, err := client.Get(target)
	if err != nil {
		return GitHubRelease{}, err
	}
	defer resp.Body.Close()

	bodyBytes, err := io.ReadAll(resp.Body)
	if err != nil {
		return GitHubRelease{}, err
	}
	if resp.StatusCode != http.StatusOK {
		return GitHubRelease{}, fmt.Errorf("HTTP %d", resp.StatusCode)
	}

	var release GitHubRelease
	if err := json.Unmarshal(bodyBytes, &release); err != nil {
		return GitHubRelease{}, err
	}
	// 部分加速源会把 GitHub 的限流 JSON 以 200 返回，校验版本号避免误判
	if release.TagName == "" {
		return GitHubRelease{}, errors.New("发布信息缺少版本号")
	}
	return release, nil
}

// compareVersions 按 Va.b.c 规则比较版本号：先比 a，a 相同比 b，b 相同比 c。
// 返回 -1 表示 a < b，0 表示相同，1 表示 a > b。缺少的段按 0 处理。
func compareVersions(a string, b string) int {
	numsA := parseVersionNumbers(a)
	numsB := parseVersionNumbers(b)

	maxLen := len(numsA)
	if len(numsB) > maxLen {
		maxLen = len(numsB)
	}
	for i := 0; i < maxLen; i++ {
		va, vb := 0, 0
		if i < len(numsA) {
			va = numsA[i]
		}
		if i < len(numsB) {
			vb = numsB[i]
		}
		if va != vb {
			if va < vb {
				return -1
			}
			return 1
		}
	}
	return 0
}

// parseVersionNumbers 将 "V1.2.3" 解析为 [1,2,3]，忽略前缀 V/v 及非数字后缀
func parseVersionNumbers(version string) []int {
	version = strings.TrimSpace(version)
	version = strings.TrimLeft(version, "vV")

	parts := strings.Split(version, ".")
	nums := make([]int, len(parts))
	for i, part := range parts {
		part = strings.TrimSpace(part)
		digits := 0
		for digits < len(part) && part[digits] >= '0' && part[digits] <= '9' {
			digits++
		}
		if digits == 0 {
			continue
		}
		if n, err := strconv.Atoi(part[:digits]); err == nil {
			nums[i] = n
		}
	}
	return nums
}

func (u *UpdateService) GetCachedRelease() GitHubRelease {
	if u.cachedRelease == nil {
		fmt.Println("release info not available")
		return GitHubRelease{}
	}
	fmt.Println("release info available")
	return *u.cachedRelease
}

// DownloadProgress 更新包下载进度，Total <= 0 表示服务端未返回文件大小
type DownloadProgress struct {
	Received int64   `json:"received"`
	Total    int64   `json:"total"`
	Percent  float64 `json:"percent"` // 总大小未知时为 -1
}

// Download 由本软件下载更新包到临时目录，并通过 onProgress 回调汇报进度
func (u *UpdateService) Download(rawURL string, onProgress func(DownloadProgress)) (string, error) {
	if strings.TrimSpace(rawURL) == "" {
		return "", errors.New("下载地址为空")
	}

	ctx, cancel := context.WithCancel(context.Background())
	u.mu.Lock()
	u.cancel = cancel
	u.mu.Unlock()
	defer func() {
		u.mu.Lock()
		u.cancel = nil
		u.mu.Unlock()
		cancel()
	}()

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, rawURL, nil)
	if err != nil {
		return "", err
	}
	req.Header.Set("User-Agent", "HopkinsonDecoder-Updater")

	// 大文件不设整体超时，避免下载过程中被中断
	resp, err := (&http.Client{}).Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("下载失败，HTTP 状态码: %d", resp.StatusCode)
	}

	dir := filepath.Join(os.TempDir(), "HopkinsonDecoder")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", err
	}

	target := filepath.Join(dir, installerName(resp.Request.URL))
	file, err := os.Create(target)
	if err != nil {
		return "", err
	}

	total := resp.ContentLength
	received := int64(0)
	lastEmit := time.Now()
	buf := make([]byte, 64*1024)

	emit := func() {
		if onProgress != nil {
			onProgress(DownloadProgress{Received: received, Total: total, Percent: percentOf(received, total)})
		}
	}
	emit()

	for {
		n, readErr := resp.Body.Read(buf)
		if n > 0 {
			if _, err := file.Write(buf[:n]); err != nil {
				file.Close()
				os.Remove(target)
				return "", err
			}
			received += int64(n)
			if time.Since(lastEmit) >= 100*time.Millisecond {
				emit()
				lastEmit = time.Now()
			}
		}
		if readErr == io.EOF {
			break
		}
		if readErr != nil {
			file.Close()
			os.Remove(target)
			return "", readErr
		}
	}

	emit()
	if err := file.Close(); err != nil {
		os.Remove(target)
		return "", err
	}
	if total > 0 && received != total {
		os.Remove(target)
		return "", errors.New("更新包下载不完整")
	}
	return target, nil
}

// CancelDownload 取消正在进行的下载
func (u *UpdateService) CancelDownload() {
	u.mu.Lock()
	cancel := u.cancel
	u.mu.Unlock()
	if cancel != nil {
		cancel()
	}
}

func percentOf(received int64, total int64) float64 {
	if total <= 0 {
		return -1
	}
	return float64(received) / float64(total) * 100
}

// installerName 取下载地址中的文件名并做安全过滤，默认使用 exe 后缀
func installerName(u *url.URL) string {
	name := filepath.Base(u.Path)
	name = strings.Map(func(r rune) rune {
		switch {
		case r >= 'a' && r <= 'z', r >= 'A' && r <= 'Z', r >= '0' && r <= '9', r == '.', r == '-', r == '_':
			return r
		}
		return '_'
	}, name)
	if name == "" || name == "." {
		name = "Hopkinson_update"
	}
	if filepath.Ext(name) == "" {
		name += ".exe"
	}
	return name
}

// Install 启动已下载的安装包。通过 cmd start 调用 ShellExecute，以便安装程序申请管理员权限。
func (u *UpdateService) Install(path string) error {
	info, err := os.Stat(path)
	if err != nil {
		return err
	}
	if info.IsDir() {
		return errors.New("安装包路径无效")
	}

	cmd := exec.Command("cmd", "/C", "start", "", path)
	cmd.SysProcAttr = &syscall.SysProcAttr{HideWindow: true}
	return cmd.Start()
}

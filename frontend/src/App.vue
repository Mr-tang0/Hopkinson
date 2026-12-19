<template>
  <div class="main-window">
    <header class="title-bar" @dblclick="WindowToggleMaximise">
      <button class="logo" type="button" title="关于" aria-label="关于" @click="aboutVisible = true">
        <img :src="logoImg" width="35" height="35" alt="" />
      </button>
      <div class="title" @click="aboutVisible = true">PIMS Hopkinson Bar 数据处理软件</div>

      <div class="window-actions" @dblclick.stop>
        <button class="window-btn minimize-btn" type="button" title="最小化" @click="WindowMinimise">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <line x1="4" y1="12" x2="22" y2="12" />
          </svg>
        </button>
        <button class="window-btn maximize-btn" type="button" title="最大化" @click="WindowToggleMaximise">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <rect x="5" y="5" width="17" height="17" rx="2" />
          </svg>
        </button>
        <button class="window-btn close-btn" type="button" title="关闭" @click="Quit">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <line x1="20" y1="4" x2="4" y2="20" />
            <line x1="4" y1="4" x2="20" y2="20" />
          </svg>
        </button>
      </div>
    </header>

    <div class="content">
      <DecoderContent v-model:about-visible="aboutVisible" />
    </div>
  </div>
</template>

<script setup>
import { ref } from 'vue';
import { WindowMinimise, WindowToggleMaximise, Quit } from '../wailsjs/runtime/runtime';
import DecoderContent from './components/DecoderContent.vue';
import logoImg from './assets/images/logo.jpg';

const aboutVisible = ref(false);
</script>

<style scoped>
.main-window {
  height: 100%;
  display: flex;
  flex-direction: column;
  background-color: #edf1f8;
  overflow: hidden;
  user-select: none;
  -webkit-user-select: none;
}

.title-bar {
  display: flex;
  width: 100%;
  height: 55px;
  align-items: center;
  gap: 10px;
  padding: 0 8px 0 14px;
  box-sizing: border-box;
  background-color: #4e69b5;
  border-bottom: 1px solid #3f579c;
  --wails-draggable: drag;
}

.logo {
  display: flex;
  align-items: center;
  padding: 0;
  border: none;
  background: transparent;
  cursor: pointer;
  --wails-draggable: no-drag;
}

.logo img {
  display: block;
  width: 35px;
  height: 35px;
  border-radius: 4px;
  object-fit: cover;
}

.title {
  font-size: 16px;
  font-weight: 600;
  letter-spacing: 0.02em;
  color: #ffffff;
  cursor: pointer;
  --wails-draggable: no-drag;
}

.window-actions {
  display: flex;
  align-items: center;
  gap: 2px;
  justify-content: flex-end;
  margin-left: auto;
  --wails-draggable: no-drag;
}

.window-btn {
  width: 42px;
  height: 42px;
  border: none;
  background: transparent;
  color: #dbe4fb;
  cursor: pointer;
  border-radius: 4px;
  display: flex;
  align-items: center;
  justify-content: center;
  transition: background-color 0.15s, color 0.15s;
  padding: 0;
}

.window-btn svg {
  width: 20px;
  height: 20px;
}

.window-btn:hover {
  background: rgba(255, 255, 255, 0.18);
  color: #ffffff;
}

.window-btn.close-btn:hover {
  background: rgba(239, 68, 68, 0.28);
  color: #ffd7d5;
}

.content {
  flex: 1;
  display: flex;
  flex-direction: row;
  background-color: #edf1f8;
  min-height: 0;
}
</style>

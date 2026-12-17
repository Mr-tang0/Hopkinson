<template>
  <Transition name="modal-fade">
    <div v-if="modelValue" class="about-overlay" @click.self="$emit('update:modelValue', false)">
      <div class="about-card">
        <button class="close-x" @click="$emit('update:modelValue', false)">&times;</button>

        <div class="about-content">
          <div class="about-logo-icon">SHPB</div>
          <h1 class="about-app-name">{{ appInfo.name }}</h1>
          
          <div class="about-details">
            <div class="detail-item">
              <span class="label">作者</span>
              <span class="value">{{ appInfo.author }}</span>
            </div>
            <div class="detail-item">
              <span class="label">版本</span>
              <span class="value">{{ appInfo.version }}</span>
            </div>
            <div class="detail-item">
              <span class="label">最后更新时间</span>
              <span class="value">{{ appInfo.lastEdit }}</span>
            </div>
          </div>

          <button class="baidu-link" @click="visitWebsite">
            <span class="link-icon">🌐</span>
            在线帮助
          </button>
        </div>
      </div>
    </div>
  </Transition>
</template>

<script setup>
import update from '../../../update.json'

// 使用 defineProps 和 defineEmits 实现 v-model 绑定
defineProps(['modelValue']);
defineEmits(['update:modelValue']);


const appInfo = {
  name: update.name,
  author: update.author,
  version: update.version,
  lastEdit: update.lastEdit,
  url: update.html
}


const visitWebsite = () => {
  window.open(appInfo.url, '_blank');
};
</script>

<style scoped>
.about-overlay {
  position: fixed;
  inset: 0;
  background: rgba(20, 27, 48, 0.55);
  backdrop-filter: blur(2px);
  display: flex;
  justify-content: center;
  align-items: center;
  z-index: 9999;
}

.about-card {
  width: 360px;
  box-sizing: border-box;
  padding: 30px 26px 22px;
  background: #ffffff;
  border: 1px solid #d9e2f1;
  border-radius: 8px;
  box-shadow: 0 20px 50px rgba(15, 23, 42, 0.28);
  position: relative;
  overflow: hidden;
  text-align: center;
  color: #1e2740;
}

.about-card::before {
  content: "";
  position: absolute;
  top: 0;
  left: 0;
  right: 0;
  height: 4px;
  background: linear-gradient(90deg, #4e69b5, #4facfe, #41b883);
}

.close-x {
  position: absolute;
  top: 10px;
  right: 12px;
  background: none;
  border: none;
  color: #8b98b4;
  font-size: 22px;
  line-height: 1;
  cursor: pointer;
}

.close-x:hover { color: #1e2740; }

.about-logo-icon {
  width: 56px;
  height: 56px;
  margin: 0 auto 14px;
  background: linear-gradient(135deg, #4e69b5, #4facfe);
  border-radius: 12px;
  display: flex;
  justify-content: center;
  align-items: center;
  font-weight: 700;
  font-size: 16px;
  letter-spacing: 0.04em;
  color: #ffffff;
  box-shadow: 0 6px 16px rgba(78, 105, 181, 0.3);
}

.about-app-name {
  margin: 0 0 16px;
  font-size: 15px;
  font-weight: 600;
  letter-spacing: 0.01em;
  color: #1e2740;
}

.about-details {
  padding: 2px 12px;
  margin-bottom: 16px;
  background: #f3f7fd;
  border: 1px solid #e2eaf6;
  border-radius: 4px;
  text-align: left;
}

.detail-item {
  display: flex;
  justify-content: space-between;
  padding: 7px 0;
  font-size: 12px;
  border-bottom: 1px solid #e2eaf6;
}

.detail-item:last-child { border-bottom: none; }

.label { color: #8b98b4; }

.value {
  color: #1e2740;
  font-weight: 500;
  font-family: Consolas, "SFMono-Regular", monospace;
}

.baidu-link {
  width: 100%;
  padding: 8px;
  background: linear-gradient(135deg, #4e69b5, #4facfe);
  border: 1px solid transparent;
  border-radius: 4px;
  color: #ffffff;
  font-family: inherit;
  font-size: 12.5px;
  font-weight: 600;
  letter-spacing: 0.02em;
  cursor: pointer;
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 8px;
  box-shadow: 0 2px 8px rgba(78, 105, 181, 0.28);
  transition: background 0.15s, box-shadow 0.15s;
}

.baidu-link:hover {
  background: linear-gradient(135deg, #3f579c, #2f8fe0);
  box-shadow: 0 4px 12px rgba(78, 105, 181, 0.34);
}

.modal-fade-enter-active, .modal-fade-leave-active { transition: all 0.3s ease; }
.modal-fade-enter-from, .modal-fade-leave-to { opacity: 0; transform: scale(0.9); }
</style>
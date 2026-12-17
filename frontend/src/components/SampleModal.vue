<template>
  <div class="sample-form-container">
    <div class="sample-form-header">
      <h2>样品参数设置</h2>
      <p>请输入样品详细信息</p>
    </div>

    <form id="sampleForm" @submit.prevent>
      <div class="sample-form-group">
        <label for="sampleNumber">样品编号</label>
        <input 
          type="text" 
          id="sampleNumber" 
          v-model="form.Number" 
          placeholder="请输入样品编号" 
          required
        >
      </div>

      <div class="sample-form-group">
        <label for="sampleName">样品名称</label>
        <input 
          type="text" 
          id="sampleName" 
          v-model="form.Name" 
          placeholder="请输入样品名称" 
          required
        >
      </div>

      <div class="sample-form-group">
        <label for="sampleMaterial">样品材质</label>
        <input 
          type="text" 
          id="sampleMaterial" 
          v-model="form.Material" 
          placeholder="请输入样品材质" 
          required
        >
      </div>

      <div class="sample-form-group">
        <label for="sampleShape">样品形状</label>
        <select id="sampleShape" v-model="form.Shape">
          <option value="cylinder">圆柱</option>
          <option value="cuboid">立方</option>
        </select>
      </div>

      <div class="sample-form-row">
        <div v-if="form.Shape === 'cylinder'" class="sample-form-group">
          <label for="sampleDiameter">截面直径ø (mm)</label>
          <input 
            type="number" 
            id="sampleDiameter" 
            v-model.number="form.Diameter" 
            placeholder="请输入直径" 
            step="0.01" 
            min="0.01"
            required
          >
        </div>

        <template v-else>
          <div class="sample-form-group">
            <label for="sampleWidth">截面宽 (mm)</label>
            <input type="number" id="sampleWidth" v-model.number="form.CrossSectionWidth" step="0.01" min="0.01" required>
          </div>
          <div class="sample-form-group">
            <label for="sampleCrossLength">截面长度 (mm)</label>
            <input type="number" id="sampleCrossLength" v-model.number="form.CrossSectionLength" step="0.01" min="0.01" required>
          </div>
        </template>
      </div>

      <div class="sample-form-row">
        <div class="sample-form-group">
          <label for="sampleLength">样品长度l (mm)</label>
          <input 
            type="number" 
            id="sampleLength" 
            v-model.number="form.Length" 
            placeholder="请输入长度" 
            step="0.01" 
            min="0.01"
            required
          >
        </div>
      </div>

      <div class="info-tag">
        自动计算样品截面积: <strong>{{ calculatedArea.toFixed(4) }}</strong> mm²
      </div>

      <div class="sample-button-group">
        <button type="button" class="btn btn-save" @click="handleSave">保存</button>
        <button type="button" class="btn btn-cancel" @click="$emit('close')">取消</button>
      </div>
    </form>
  </div>
</template>

<script setup>
import { onMounted, reactive, computed, inject, toRaw } from 'vue';
import { LoadConfig, SaveSampleConfig} from '../../wailsjs/go/main/App';

const notify = inject('globalNotify');
const emit = defineEmits(['close', 'save']);

// 响应式表单，字段名首字母大写以匹配 Go 结构体习惯
const form = reactive({
  Number: '1',
  Name: 'Fe',
  Material: '测试',
  Shape: 'cylinder',
  Diameter: 4.5,
  CrossSectionWidth: 4.5,
  CrossSectionLength: 4.5,
  Length: 4.5
});


onMounted(async () => {
  try {
    const res = await LoadConfig();
    if (res && res.sample) {
      form.Number = res.sample.Number;
      form.Name = res.sample.Name;
      form.Material = res.sample.Material;
      form.Shape = res.sample.Shape || 'cylinder';
      form.Diameter = res.sample.Diameter;
      form.CrossSectionWidth = res.sample.CrossSectionWidth || 4.5;
      form.CrossSectionLength = res.sample.CrossSectionLength || 4.5;
      form.Length = res.sample.Length;
    }
  } catch (err) {
    console.error("加载配置失败:", err);
  }
});

const calculatedArea = computed(() => {
  if (form.Shape === 'cuboid') {
    return Number(form.CrossSectionWidth) * Number(form.CrossSectionLength);
  }
  const r = form.Diameter / 2;
  return Math.PI * r * r;
});

const handleSave = async () => {
  const dimensions = form.Shape === 'cuboid'
    ? [form.CrossSectionWidth, form.CrossSectionLength, form.Length]
    : [form.Diameter, form.Length];
  if (!form.Number || !form.Name || !form.Material || dimensions.some(value => !Number.isFinite(value) || value <= 0) || !Number.isFinite(calculatedArea.value) || calculatedArea.value <= 0) {
    if (notify) notify("请填写完整的样品信息", "warning");
    return;
  }

  try {
    const rawData = {
      ...toRaw(form),
      Area: calculatedArea.value
    };

    const success = await SaveSampleConfig({...rawData});
    if (!success) throw new Error('配置写入失败');
    emit('save', rawData);
    if (notify) notify("样品参数保存成功", "success");
    emit('close');
  } catch (err) {
    if (notify) notify("保存失败: " + err, "error");
  }
};

</script>

<style scoped>
/* 深靛蓝标题条 + 浅蓝灰表单区 */
.sample-form-container {
  width: 520px;
  max-width: 92vw;
  max-height: 90vh;
  box-sizing: border-box;
  overflow-y: auto;
  flex-shrink: 0;
  background: #ffffff;
  border: 1px solid #d9e2f1;
  border-radius: 8px;
  box-shadow: 0 20px 50px rgba(15, 23, 42, 0.28);
  color: #1e2740;
  text-align: left;
}

.sample-form-header {
  margin: 0 0 16px;
  padding: 14px 22px 13px;
  background: linear-gradient(135deg, #4e69b5, #4facfe);
}

.sample-form-header h2 {
  margin: 0;
  font-size: 14px;
  font-weight: 600;
  letter-spacing: 0.02em;
  color: #ffffff;
}

.sample-form-header p {
  margin: 4px 0 0;
  font-size: 12px;
  color: rgba(255, 255, 255, 0.82);
}

#sampleForm {
  padding: 0 22px 18px;
}

.sample-form-group {
  margin-bottom: 12px;
  display: flex;
  flex-direction: column;
  gap: 5px;
}

.sample-form-row {
  display: flex;
  gap: 14px;
}

.sample-form-row .sample-form-group {
  flex: 1;
  min-width: 0;
}

label {
  font-size: 12px;
  font-weight: 500;
  color: #4d5b78;
}

input, select {
  width: 100%;
  min-width: 0;
  box-sizing: border-box;
  padding: 7px 9px;
  font-family: inherit;
  font-size: 12.5px;
  color: #1e2740;
  background-color: #ffffff;
  border: 1px solid #cfdaea;
  border-radius: 4px;
  transition: border-color 0.15s, box-shadow 0.15s;
}

select {
  padding-right: 26px;
  background-image: url("data:image/svg+xml,%3csvg xmlns='http://www.w3.org/2000/svg' fill='none' viewBox='0 0 20 20'%3e%3cpath stroke='%238b98b4' stroke-linecap='round' stroke-linejoin='round' stroke-width='1.6' d='M6 8l4 4 4-4'/%3e%3c/svg%3e");
  background-repeat: no-repeat;
  background-position: right 8px center;
  background-size: 13px 13px;
  appearance: none;
  -webkit-appearance: none;
  cursor: pointer;
}

input:hover, select:hover {
  border-color: #b3c5de;
}

input:focus, select:focus {
  outline: none;
  border-color: #2f8fe0;
  box-shadow: 0 0 0 3px rgba(79, 172, 254, 0.18);
}

.info-tag {
  margin: 4px 0 18px;
  padding: 8px 10px;
  font-size: 12px;
  color: #4d5b78;
  background: #eef4fe;
  border-left: 3px solid #4facfe;
  border-radius: 0 3px 3px 0;
}

.info-tag strong {
  font-family: Consolas, "SFMono-Regular", monospace;
  color: #1e2740;
}

.sample-button-group {
  display: flex;
  justify-content: flex-end;
  gap: 8px;
  margin-top: 18px;
  padding-top: 14px;
  border-top: 1px solid #e7edf7;
}

.btn {
  padding: 7px 18px;
  font-family: inherit;
  font-size: 12px;
  font-weight: 600;
  letter-spacing: 0.02em;
  border: 1px solid transparent;
  border-radius: 4px;
  cursor: pointer;
  transition: background 0.15s, border-color 0.15s, color 0.15s, box-shadow 0.15s;
}

.btn-save {
  background: linear-gradient(135deg, #4e69b5, #4facfe);
  border-color: transparent;
  color: #ffffff;
  box-shadow: 0 2px 8px rgba(78, 105, 181, 0.28);
}

.btn-save:hover {
  background: linear-gradient(135deg, #3f579c, #2f8fe0);
  box-shadow: 0 4px 12px rgba(78, 105, 181, 0.34);
}

.btn-cancel {
  background: #ffffff;
  border-color: #cfdaea;
  color: #4d5b78;
}

.btn-cancel:hover {
  background: #f2f7fe;
  border-color: #b3c5de;
  color: #4e69b5;
}
</style>

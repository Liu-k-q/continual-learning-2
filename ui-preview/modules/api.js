export async function request(route, params = {}) {
  const response = await fetch(`/api/${route}?${new URLSearchParams(params)}`, {signal: AbortSignal.timeout(15000)});
  let body;
  try { body = await response.json(); } catch { throw new Error('本地服务未启动或返回格式异常，请运行 start.ps1，再重试。'); }
  if (!response.ok) throw new Error(body.error || '读取失败，请重试。');
  return body;
}
export const imageUrl = (record, task, sample) => `/api/sample?${new URLSearchParams({record, task, sample})}`;
export function download(name, text, mime) {
  const url = URL.createObjectURL(new Blob([text], {type: mime}));
  const a = document.createElement('a'); a.href = url; a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

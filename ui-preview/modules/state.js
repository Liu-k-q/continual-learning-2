const query = new URLSearchParams(location.hash.slice(1));
export const state = {
  page: ['workspace','records','components'].includes(query.get('page')) ? query.get('page') : 'workspace',
  tab: ['overview','samples','evaluation'].includes(query.get('tab')) ? query.get('tab') : 'overview',
  record: query.get('record') || '', task: Math.max(0, Number(query.get('task')) || 0),
  stage: query.has('stage') ? Math.max(0, Number(query.get('stage')) || 0) : null,
  sample: Math.max(0, Number(query.get('sample')) || 0), category: query.get('category') || '',
  search: '', dataset: '', method: '', seed: '', component: '', layer: '', componentTask: '',
  comparison: query.get('comparison') || '', drawer: false,
};
export function save() {
  const keys = ['page','tab','record','task','stage','sample','category','comparison'];
  history.replaceState(null, '', '#'+new URLSearchParams(keys.filter(k=>state[k]!==null).map(k=>[k,state[k]])));
}

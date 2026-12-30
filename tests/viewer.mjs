import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';

const html=fs.readFileSync('results/index.html','utf8');
const elements = Object.fromEntries([...html.matchAll(/id="(\w+)"/g)].map(([,id])=>[id,{}]));
elements.seed.add = option => {elements.seed.value ??= option.value};
elements.filter.value='rise';
const document={getElementById: id=>elements[id]};
class Option { constructor(text,value){this.value=value} }
vm.runInNewContext(html.split('<script>')[1].split('</script>')[0],{document,Option});
assert.equal(elements.pos.textContent,'1 / 103');
elements.prev.onclick();
assert.equal(elements.pos.textContent,'103 / 103');
elements.next.onclick();
assert.equal(elements.pos.textContent,'1 / 103');
elements.filter.value='all';
elements.seed.value='43';
elements.seed.onchange();
assert.equal(elements.pos.textContent,'1 / 1024');
assert.equal(elements.body.innerHTML.match(/<tr>/g).length,7);
elements.filter.value='diff';
elements.filter.onchange();
assert.match(elements.pos.textContent,/^1 \/ [1-9]/);

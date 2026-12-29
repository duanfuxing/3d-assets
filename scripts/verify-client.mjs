import { readFile } from 'node:fs/promises'
import assert from 'node:assert/strict'
import { AssetClient } from './client.mjs'

const api = new AssetClient('http://127.0.0.1:'+process.env.API_PORT,process.env.API_KEY)
const id = (await readFile('var/demo.id','utf8')).trim()
const demo = await api.request('assets/'+id)
const image = new Blob([await readFile('../hydual/samples/demo.png')],{type:'image/png'})
const p = demo.versions[0].manifest.config
const seen = []
const final = await api.progressive(image, async v=>{
  assert.equal(v.assetId,id)
  assert.ok(v.model.startsWith('https://'))
  assert.ok(v.model.includes('/3d-assets/'))
  seen.push(v.versionId)
},{height:p.height_m,seed:p.seed})
assert.equal(seen.length,2)
assert.notEqual(seen[0],seen[1])
assert.equal(final.versionId,demo.preferred)
console.log('Quick to fine client adapter verified')

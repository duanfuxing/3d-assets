// Server-side adapter for Node 22. Never bundle the API key into a public client.
export class AssetClient {
  constructor(endpoint, key) {
    const url = new URL(endpoint)
    if (url.protocol !== 'https:' && url.hostname !== '127.0.0.1') throw Error('TLS required')
    this.endpoint = url.origin
    this.key = key
  }
  async request(path, {method='GET', body, idempotencyKey, signal}={}) {
    const headers = {Authorization: 'Bearer '+this.key}
    if (typeof body==='string'&&body) headers['Content-Type']='application/json'
    if (idempotencyKey) headers['Idempotency-Key'] = idempotencyKey
    const response = await fetch(this.endpoint+'/v1/'+path,{method,body,headers,redirect:'error',signal})
    const data = await response.json()
    if (!response.ok) throw Object.assign(Error(data.code),{status:response.status,requestId:data.request_id})
    return data
  }
  tagging(id){return this.request('assets/'+encodeURIComponent(id)+'/tagging')}
  tag(id,{force=false}={}){return this.request('assets/'+encodeURIComponent(id)+'/tagging?force='+force,{method:'POST'})}
  tagBatch(assetIds,{force=false}={}){return this.request('tagging/batch',{method:'POST',body:JSON.stringify({asset_ids:assetIds,force})})}
  correctTags(id,version,labels){return this.request('assets/'+encodeURIComponent(id)+'/tagging',{method:'PUT',body:JSON.stringify({version,labels})})}
  categories(){return this.request('library/categories')}
  library({q='',category='',offset=0,limit=30}={}){
    return this.request('library?'+new URLSearchParams({q,category,offset,limit}))
  }
  search(q,{scope='all',offset=0,limit=20}={}){
    return this.request('search?'+new URLSearchParams({q,scope,offset,limit}))
  }
  similar(image,{q='',scope='all',limit=12,signal}={}){
    const body=new FormData()
    body.set('image',image,'source')
    if(q)body.set('q',q)
    body.set('scope',scope)
    body.set('limit',String(limit))
    return this.request('search/image',{method:'POST',body,signal})
  }
  resolve({q='',image,generateIfMissing=false,mode='quick',name='',description='',height=1,seed=42,idempotencyKey,signal}={}){
    const body=new FormData()
    if(image)body.set('image',image,'source')
    for(const [k,v] of Object.entries({q,generate_if_missing:generateIfMissing,mode,name,description,height_m:height,seed}))body.set(k,String(v))
    return this.request('resolve',{method:'POST',body,idempotencyKey,signal})
  }
  submit(image,{name='道具',description='',height=1,seed=42,mode='quick',idempotencyKey,signal}={}) {
    const body = new FormData()
    body.set('image',image,'source')
    for (const [key,value] of Object.entries({name,description,height_m:height,seed,mode})) body.set(key,String(value))
    return this.request('tasks',{method:'POST',body,idempotencyKey,signal})
  }
  async wait(id, signal=AbortSignal.timeout(600000)) {
    for (;;) {
      const task = await this.request('tasks/'+encodeURIComponent(id),{signal})
      if (task.state === 'completed') {
        const asset = await this.request('assets/'+task.asset_id,{signal})
        const version = asset.versions.find(v=>v.id===task.result.version_id)
        if (!version) throw Error('missing version')
        return {assetId:asset.asset_id,versionId:version.id,model:version.urls.model,quality:version.manifest.quality}
      }
      if (['failed','cancelled'].includes(task.state)) throw Error(task.error||task.state)
      await new Promise(resolve=>setTimeout(resolve,1250))
    }
  }
  refine(assetId,{mode='fine',idempotencyKey=crypto.randomUUID(),signal}={}) {
    if(!['fine','hd'].includes(mode)) throw Error('invalid refinement mode')
    return this.request('assets/'+encodeURIComponent(assetId)+'/refine?mode='+mode,{method:'POST',body:'',idempotencyKey,signal})
  }
  async progressive(image,replace,options={}) {
    const finalMode=options.finalMode??'fine'
    if(!['fine','hd'].includes(finalMode)) throw Error('invalid final mode')
    const {signal=AbortSignal.timeout(600000),idempotencyKey=crypto.randomUUID()}=options
    const quick=await this.submit(image,{...options,mode:'quick',idempotencyKey,signal})
    const initial=await this.wait(quick.task_id,signal)
    await replace(initial)
    const fine=await this.refine(initial.assetId,{mode:finalMode,signal})
    const final=await this.wait(fine.task_id,signal)
    await replace(final)
    return final
  }
}
